"""Train Recognition V2 from scratch on prepared CelebA identity manifests."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.recognition_v2.arcface import ArcFaceHead
from src.recognition_v2.model import build_model
from src.recognition_v2.pipeline import load_manifest, read_manifest, validate_split_manifests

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


def sample_validation_pairs(embeddings, labels, seed: int = 42, pairs_per_identity: int = 20):
    """Build deterministic, balanced, identity-stratified validation pairs."""
    if pairs_per_identity < 1:
        raise ValueError("pairs_per_identity must be positive")
    vectors = np.asarray(embeddings, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if vectors.ndim != 2 or len(vectors) != len(labels) or not len(labels):
        raise ValueError("Embeddings and labels must be nonempty and have matching rows")
    rng = np.random.default_rng(seed)
    by_identity = {}
    for index, label in enumerate(labels):
        by_identity.setdefault(int(label), []).append(index)
    identities = sorted(by_identity)
    if len(identities) < 2:
        raise ValueError("Validation needs at least two held-out identities")

    positive_pairs = []
    for identity in identities:
        indices = by_identity[identity]
        pair_count = min(pairs_per_identity, len(indices) * (len(indices) - 1) // 2)
        chosen = set()
        while len(chosen) < pair_count:
            left, right = rng.choice(indices, size=2, replace=False)
            chosen.add((min(int(left), int(right)), max(int(left), int(right))))
        positive_pairs.extend((left, right, True) for left, right in sorted(chosen))
    if not positive_pairs:
        raise ValueError("Validation needs at least two images for a held-out identity")

    negative_pairs = []
    identity_order = list(identities)
    rng.shuffle(identity_order)
    identity_positions = {identity: index for index, identity in enumerate(identities)}
    for pair_index in range(len(positive_pairs)):
        identity = identity_order[pair_index % len(identity_order)]
        other_index = int(rng.integers(len(identities) - 1))
        anchor_index = identity_positions[identity]
        if other_index >= anchor_index:
            other_index += 1
        other = identities[other_index]
        left = int(rng.choice(by_identity[identity]))
        right = int(rng.choice(by_identity[other]))
        negative_pairs.append((left, right, False))
    pairs = positive_pairs + negative_pairs
    rng.shuffle(pairs)
    left = np.asarray([pair[0] for pair in pairs], dtype=np.int64)
    right = np.asarray([pair[1] for pair in pairs], dtype=np.int64)
    same = np.asarray([pair[2] for pair in pairs], dtype=bool)
    similarities = np.sum(vectors[left] * vectors[right], axis=1)
    return similarities.astype(np.float32), same


def calibrate_verification_threshold(similarities, same_identity):
    """Choose the threshold with best balanced accuracy on validation pairs."""
    scores = np.asarray(similarities, dtype=np.float64).reshape(-1)
    same = np.asarray(same_identity, dtype=bool).reshape(-1)
    if len(scores) != len(same) or not len(scores) or not same.any() or same.all():
        raise ValueError("Threshold calibration needs both positive and negative validation pairs")
    if not np.isfinite(scores).all():
        raise ValueError("Validation similarities must be finite")
    values = np.unique(scores)
    midpoints = (values[:-1] + values[1:]) / 2.0
    candidates = np.concatenate(([-1.0], midpoints, [1.0]))
    positive_scores = np.sort(scores[same])
    negative_scores = np.sort(scores[~same])
    tpr = (len(positive_scores) - np.searchsorted(positive_scores, candidates, side="left")) / len(positive_scores)
    tnr = np.searchsorted(negative_scores, candidates, side="left") / len(negative_scores)
    balanced = (tpr + tnr) / 2.0
    best_indices = np.flatnonzero(balanced == balanced.max())
    best_index = min(best_indices, key=lambda index: abs(candidates[index] - 0.5))
    return {"threshold": float(candidates[best_index]), "balanced_accuracy": float(balanced[best_index])}


def validate_embeddings(model, dataset, negative_margin: float = 0.5, threshold: float = 0.5, seed: int = 42, pairs_per_identity: int = 20):
    """Evaluate reproducible same/different pairs on held-out identities."""
    vectors, identities = [], []
    for images, labels in dataset:
        vectors.append(model(images, training=False).numpy())
        identities.append(labels.numpy())
    if not vectors:
        raise ValueError("Validation dataset is empty")
    vectors = np.concatenate(vectors, axis=0)
    identities = np.concatenate(identities, axis=0)
    similarities, same = sample_validation_pairs(vectors, identities, seed, pairs_per_identity)
    positive_loss = np.square(1.0 - similarities[same])
    negative_loss = np.square(np.maximum(similarities[~same] - negative_margin, 0.0))
    loss = (positive_loss.sum() + negative_loss.sum()) / len(same)
    accuracy = np.mean((similarities >= threshold) == same)
    calibrated = calibrate_verification_threshold(similarities, same)
    return {"loss": float(loss), "accuracy": float(accuracy), "images": int(len(vectors)), "pairs": int(len(same)), **{f"calibrated_{key}": value for key, value in calibrated.items()}}


def train(args):
    if (args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or
            args.patience < 1 or args.lr_patience < 1 or not 0 < args.lr_factor < 1 or
            args.min_learning_rate <= 0 or args.pairs_per_identity < 1):
        raise ValueError("epochs, batch size, and learning rate must be positive")
    tf.keras.utils.set_random_seed(args.seed)
    split_paths = [args.train_manifest, args.validation_manifest]
    if args.test_manifest is not None:
        split_paths.append(args.test_manifest)
    validate_split_manifests(*split_paths)
    train_rows = read_manifest(args.train_manifest)
    train_identities = sorted({row["identity"] for row in train_rows})
    train_mapping = {identity: index for index, identity in enumerate(train_identities)}
    if any(int(row["label"]) != train_mapping[row["identity"]] for row in train_rows):
        raise ValueError("Training labels must follow the sorted, zero-based training identity mapping")
    validation_rows = read_manifest(args.validation_manifest)
    validation_identities = sorted({row["identity"] for row in validation_rows})
    validation_mapping = {identity: index for index, identity in enumerate(validation_identities)}
    if any(int(row["label"]) != validation_mapping[row["identity"]] for row in validation_rows):
        raise ValueError("Validation labels must follow the sorted, split-local identity mapping")
    validation_counts = Counter(row["identity"] for row in validation_rows)
    if sum(count >= 2 for count in validation_counts.values()) < 1 or len(validation_identities) < 2:
        raise ValueError("Validation needs at least two identities and two images for at least one identity")
    val_ds = load_manifest(args.validation_manifest, args.image_root, False, args.batch_size, args.seed, args.cache)
    test_ds = (
        load_manifest(args.test_manifest, args.image_root, False, args.batch_size, args.seed, args.cache)
        if args.test_manifest is not None
        else None
    )
    if args.max_train_samples < 0:
        raise ValueError("max_train_samples cannot be negative")
    classes = len(train_identities)
    if classes < 2:
        raise ValueError("Training manifest must contain at least two identities")
    model = build_model(args.embedding_dim, args.width)
    head = ArcFaceHead(classes, args.embedding_dim, args.margin, args.scale)
    head(model(tf.zeros((1, 112, 112, 3))), tf.zeros((1,), tf.int32))
    optimizer = tf.keras.optimizers.AdamW(args.learning_rate, weight_decay=args.weight_decay)
    optimizer.build(model.trainable_variables + head.trainable_variables)
    signature = json.dumps({
        "embedding_dim": args.embedding_dim,
        "width": args.width,
        "train_identity_labels": train_mapping,
        "validation_identity_labels": validation_mapping,
        "margin": args.margin,
        "scale": args.scale,
        "seed": args.seed,
    }, sort_keys=True)
    ckpt = tf.train.Checkpoint(
        model=model,
        head=head,
        optimizer=optimizer,
        epoch=tf.Variable(0, dtype=tf.int64),
        wait=tf.Variable(0, dtype=tf.int64),
        lr_wait=tf.Variable(0, dtype=tf.int64),
        best_validation_loss=tf.Variable(float("inf"), dtype=tf.float32),
        config_signature=tf.Variable(signature, dtype=tf.string, trainable=False),
    )
    run = args.output / args.run_name
    latest = tf.train.CheckpointManager(ckpt, str(run / "latest"), max_to_keep=3)
    best = tf.train.CheckpointManager(ckpt, str(run / "best"), max_to_keep=1)
    run.mkdir(parents=True, exist_ok=True)
    training_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    training_config["initialization"] = "random"
    training_config["devices"] = [
        device.name for device in tf.config.list_logical_devices("GPU")
    ] or ["CPU"]
    (run / "training_config.json").write_text(
        json.dumps(training_config, indent=2) + "\n", encoding="utf-8"
    )
    if args.resume:
        if not latest.latest_checkpoint:
            raise FileNotFoundError(f"No checkpoint to resume in {run}")
        status = ckpt.restore(latest.latest_checkpoint)
        status.assert_existing_objects_matched()
        if ckpt.config_signature.numpy().decode("utf-8") != signature:
            raise ValueError("Checkpoint architecture or training identity mapping does not match this run")
    writer = tf.summary.create_file_writer(str(run / "tensorboard"))
    history_path = run / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    for index in range(int(ckpt.epoch.numpy()), args.epochs):
        train_ds = load_manifest(args.train_manifest, args.image_root, True, args.batch_size, args.seed + index, args.cache)
        if args.max_train_samples:
            train_ds = train_ds.take(max(1, (args.max_train_samples + args.batch_size - 1) // args.batch_size))
        train_stats = epoch(model, head, train_ds, optimizer)
        val_stats = validate_embeddings(
            model,
            val_ds,
            args.validation_margin,
            args.verification_threshold,
            seed=args.seed,
            pairs_per_identity=args.pairs_per_identity,
        )
        row = {"epoch": index + 1, "train": train_stats, "validation": val_stats}
        history.append(row)
        with writer.as_default():
            tf.summary.scalar("train/loss", train_stats["loss"], step=index + 1)
            tf.summary.scalar("train/identity_accuracy", train_stats["accuracy"], step=index + 1)
            tf.summary.scalar("validation/pairwise_loss", val_stats["loss"], step=index + 1)
            tf.summary.scalar("validation/pairwise_accuracy", val_stats["accuracy"], step=index + 1)
            tf.summary.scalar("validation/calibrated_threshold", val_stats["calibrated_threshold"], step=index + 1)
            tf.summary.scalar("validation/calibrated_balanced_accuracy", val_stats["calibrated_balanced_accuracy"], step=index + 1)
        writer.flush()
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        is_best = val_stats["loss"] < float(ckpt.best_validation_loss.numpy())
        if is_best:
            ckpt.best_validation_loss.assign(val_stats["loss"])
            ckpt.wait.assign(0)
            ckpt.lr_wait.assign(0)
        else:
            ckpt.wait.assign_add(1)
            ckpt.lr_wait.assign_add(1)
            if int(ckpt.lr_wait.numpy()) >= args.lr_patience:
                current_lr = float(tf.keras.backend.get_value(optimizer.learning_rate))
                new_lr = max(args.min_learning_rate, current_lr * args.lr_factor)
                if new_lr < current_lr:
                    optimizer.learning_rate.assign(new_lr)
                    LOG.info("reducing learning rate to %.3g", new_lr)
                ckpt.lr_wait.assign(0)
        ckpt.epoch.assign(index + 1)
        latest.save(checkpoint_number=index + 1)
        if is_best:
            best.save(checkpoint_number=index + 1)
        LOG.info("epoch %d: train=%s validation=%s", index + 1, train_stats, val_stats)
        if int(ckpt.wait.numpy()) >= args.patience:
            break
    writer.close()

    if not best.latest_checkpoint:
        raise RuntimeError(f"Training completed without a best checkpoint in {run}")
    ckpt.restore(best.latest_checkpoint).assert_existing_objects_matched()
    validation_results = validate_embeddings(
        model,
        val_ds,
        args.validation_margin,
        args.verification_threshold,
        seed=args.seed,
        pairs_per_identity=args.pairs_per_identity,
    )
    (run / "validation_results.json").write_text(
        json.dumps(validation_results, indent=2) + "\n", encoding="utf-8"
    )
    if test_ds is not None:
        test_results = validate_embeddings(
            model,
            test_ds,
            args.validation_margin,
            validation_results["calibrated_threshold"],
            seed=args.seed,
            pairs_per_identity=args.pairs_per_identity,
        )
        test_results = {
            key: value for key, value in test_results.items()
            if not key.startswith("calibrated_")
        }
        test_results["verification_threshold"] = validation_results["calibrated_threshold"]
        test_results["threshold_source"] = "validation"
        (run / "test_results.json").write_text(
            json.dumps(test_results, indent=2) + "\n", encoding="utf-8"
        )
    model.save(run / "face_embedding.keras")
    return run


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path)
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
    parser.add_argument("--pairs-per-identity", type=int, default=20)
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
