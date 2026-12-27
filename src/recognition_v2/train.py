"""Train Recognition V2 from scratch on prepared CelebA identity manifests."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.recognition_v2.arcface import ArcFaceHead
from src.recognition_v2.model import build_model
from src.recognition_v2.pipeline import load_manifest

LOG = logging.getLogger("recognition_v2.train")


def epoch(model, head, dataset, optimizer=None):
    losses, correct, total = [], 0, 0
    for images, labels in dataset:
        with tf.GradientTape() as tape:
            embeddings = model(images, training=optimizer is not None)
            logits = head(embeddings, labels)
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True))
        if optimizer is not None:
            variables = model.trainable_variables + head.trainable_variables
            gradients = tape.gradient(loss, variables)
            if any(g is None for g in gradients):
                raise RuntimeError("Disconnected trainable variable in Recognition V2")
            optimizer.apply_gradients(zip(gradients, variables))
        n = int(tf.shape(labels)[0])
        losses.append(float(loss.numpy()) * n)
        correct += int(tf.reduce_sum(tf.cast(tf.argmax(logits, 1, output_type=labels.dtype) == labels, tf.int32)).numpy())
        total += n
    if not total:
        raise ValueError("Dataset produced no full batches; lower batch size or add data")
    return {"loss": sum(losses) / total, "accuracy": correct / total, "images": total}


def validate_embeddings(model, dataset, negative_margin: float = 0.5, threshold: float = 0.5):
    """Evaluate same/different identity pairs on held-out identities."""
    vectors, identities = [], []
    for images, labels in dataset:
        vectors.append(model(images, training=False).numpy())
        identities.append(labels.numpy())
    if not vectors:
        raise ValueError("Validation dataset is empty")
    vectors = np.concatenate(vectors, axis=0)
    identities = np.concatenate(identities, axis=0)
    by_identity = {}
    for index, label in enumerate(identities):
        by_identity.setdefault(int(label), []).append(index)
    positive_pairs = [(indices[0], indices[1]) for indices in by_identity.values() if len(indices) >= 2]
    if len(by_identity) < 2 or not positive_pairs:
        raise ValueError("Validation needs at least two identities and two images for one identity")
    negative_pairs = []
    ordered_ids = sorted(by_identity)
    for offset, identity in enumerate(ordered_ids):
        other = ordered_ids[(offset + 1) % len(ordered_ids)]
        negative_pairs.append((by_identity[identity][0], by_identity[other][0]))
    pairs = positive_pairs + negative_pairs
    similarities = np.asarray([
        np.dot(vectors[left], vectors[right]) for left, right in pairs
    ], dtype=np.float32)
    same = np.asarray([True] * len(positive_pairs) + [False] * len(negative_pairs))
    positive_loss = np.square(1.0 - similarities[same])
    negative_loss = np.square(np.maximum(similarities[~same] - negative_margin, 0.0))
    loss = (positive_loss.sum() + negative_loss.sum()) / len(pairs)
    accuracy = np.mean((similarities >= threshold) == same)
    return {"loss": float(loss), "accuracy": float(accuracy), "images": int(len(vectors)), "pairs": len(pairs)}


def train(args):
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("epochs, batch size, and learning rate must be positive")
    tf.keras.utils.set_random_seed(args.seed)
    train_ds = load_manifest(args.train_manifest, args.image_root, True, args.batch_size, args.seed, args.cache)
    val_ds = load_manifest(args.validation_manifest, args.image_root, False, args.batch_size, args.seed, args.cache)
    if args.max_train_samples:
        if args.max_train_samples < 1:
            raise ValueError("max_train_samples must be positive")
        train_ds = train_ds.take(max(1, (args.max_train_samples + args.batch_size - 1) // args.batch_size))
    with args.train_manifest.open(newline="", encoding="utf-8") as stream:
        classes = len({row["identity"] for row in csv.DictReader(stream)})
    if classes < 2:
        raise ValueError("Training manifest must contain at least two identities")
    model = build_model(args.embedding_dim, args.width)
    head = ArcFaceHead(classes, args.embedding_dim, args.margin, args.scale)
    head(model(tf.zeros((1, 112, 112, 3))), tf.zeros((1,), tf.int32))
    optimizer = tf.keras.optimizers.AdamW(args.learning_rate, weight_decay=args.weight_decay)
    ckpt = tf.train.Checkpoint(model=model, head=head, optimizer=optimizer, epoch=tf.Variable(0, dtype=tf.int64))
    run = args.output / args.run_name
    latest = tf.train.CheckpointManager(ckpt, str(run / "latest"), max_to_keep=3)
    best = tf.train.CheckpointManager(ckpt, str(run / "best"), max_to_keep=1)
    run.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if not latest.latest_checkpoint:
            raise FileNotFoundError(f"No checkpoint to resume in {run}")
        ckpt.restore(latest.latest_checkpoint).expect_partial()
    writer = tf.summary.create_file_writer(str(run / "tensorboard"))
    history_path = run / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    best_loss = min((item.get("validation", {}).get("loss", float("inf")) for item in history), default=float("inf"))
    wait, lr_wait = 0, 0
    for index in range(int(ckpt.epoch.numpy()), args.epochs):
        train_stats = epoch(model, head, train_ds, optimizer)
        val_stats = validate_embeddings(model, val_ds, args.validation_margin, args.verification_threshold)
        row = {"epoch": index + 1, "train": train_stats, "validation": val_stats}
        history.append(row)
        with writer.as_default():
            tf.summary.scalar("train/loss", train_stats["loss"], step=index + 1)
            tf.summary.scalar("train/identity_accuracy", train_stats["accuracy"], step=index + 1)
            tf.summary.scalar("validation/pairwise_loss", val_stats["loss"], step=index + 1)
            tf.summary.scalar("validation/pairwise_accuracy", val_stats["accuracy"], step=index + 1)
        writer.flush()
        history_path.write_text(json.dumps(history, indent=2) + "\n")
        ckpt.epoch.assign(index + 1)
        latest.save(checkpoint_number=index + 1)
        if val_stats["loss"] < best_loss:
            best_loss, wait, lr_wait = val_stats["loss"], 0, 0
            best.save(checkpoint_number=index + 1)
        else:
            wait += 1
            lr_wait += 1
            if lr_wait >= args.lr_patience:
                current_lr = float(tf.keras.backend.get_value(optimizer.learning_rate))
                new_lr = max(args.min_learning_rate, current_lr * args.lr_factor)
                if new_lr < current_lr:
                    optimizer.learning_rate.assign(new_lr)
                    LOG.info("reducing learning rate to %.3g", new_lr)
                lr_wait = 0
            if wait >= args.patience:
                break
        LOG.info("epoch %d: train=%s validation=%s", index + 1, train_stats, val_stats)
    return run


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/recognition_v2"))
    parser.add_argument("--run-name", default="local")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--width", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--scale", type=float, default=64.0)
    parser.add_argument("--validation-margin", type=float, default=0.5)
    parser.add_argument("--verification-threshold", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Limit a smoke run to the first N shuffled training samples")
    parser.add_argument("--resume", action="store_true")
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(f"Training run: {train(build_parser().parse_args())}")


if __name__ == "__main__":
    main()
