"""Train the recognition CNN and ArcFace head from random initialization."""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.recognition.arcface import ArcFaceHead
from src.recognition.dataset import WebFaceRecordDataset, image_split, make_tf_dataset
from src.recognition.model import build_model
from src.recognition.models.embedding_model import build_embedding_model

LOG = logging.getLogger("recognition.train")


def _epoch(model, head, data, optimizer=None, mixed_precision=False):
    training = optimizer is not None
    loss_sum = 0.0
    correct = total = batches = 0
    for images, labels in data:
        with tf.GradientTape() as tape:
            embeddings = model(images, training=training)
            logits = head(embeddings, labels)
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True))
            if model.losses:
                loss += tf.add_n(model.losses)
            scale_api = None
            if training and mixed_precision:
                if hasattr(optimizer, "scale_loss"):
                    # Keras 3 / current TensorFlow. This call must be recorded
                    # by the active tape or the scaled loss has no gradient.
                    tape_loss = optimizer.scale_loss(loss)
                    scale_api = "keras3"
                elif hasattr(optimizer, "get_scaled_loss"):
                    # Older tf.keras LossScaleOptimizer API.
                    tape_loss = optimizer.get_scaled_loss(loss)
                    scale_api = "legacy"
                else:
                    raise TypeError("Mixed precision requires a TensorFlow LossScaleOptimizer")
            else:
                tape_loss = loss
        if training:
            variables = model.trainable_variables + head.trainable_variables
            grads = tape.gradient(tape_loss, variables)
            if scale_api == "legacy":
                if not hasattr(optimizer, "get_unscaled_gradients"):
                    raise TypeError("Legacy loss scaling optimizer is missing get_unscaled_gradients()")
                grads = optimizer.get_unscaled_gradients(grads)
            missing = [getattr(variable, "path", variable.name) for gradient, variable in zip(grads, variables) if gradient is None]
            if missing:
                raise RuntimeError("Disconnected trainable variables have no gradient: " + ", ".join(missing))
            optimizer.apply_gradients(zip(grads, variables))
        predicted = tf.argmax(logits, axis=1, output_type=labels.dtype)
        n = int(tf.shape(labels)[0].numpy())
        loss_sum += float(loss.numpy()) * n
        correct += int(tf.reduce_sum(tf.cast(predicted == labels, tf.int32)).numpy())
        total += n
        batches += 1
    if not total:
        raise RuntimeError("No decodable images were produced by the dataset pipeline")
    return {"loss": loss_sum / total, "accuracy": correct / total, "images": total, "batches": batches}


def train(args) -> Path:
    if args.epochs <= 0 or args.batch_size <= 0 or args.workers <= 0 or args.learning_rate <= 0:
        raise ValueError("epochs, batch size, workers, and learning rate must be positive")
    gpus = tf.config.list_physical_devices("GPU")
    requested = args.device
    if requested == "gpu" and not gpus:
        raise RuntimeError("GPU was requested, but TensorFlow reports no CUDA GPU")
    device = "/GPU:0" if requested == "gpu" or (requested == "auto" and gpus) else "/CPU:0"
    mixed = bool(args.mixed_precision and device.startswith("/GPU"))
    if args.mixed_precision and not mixed:
        LOG.warning("Mixed precision requested but no GPU is available; using float32 on CPU")
    tf.keras.utils.set_random_seed(args.seed)
    if mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    dataset = WebFaceRecordDataset(args.dataset)
    labels = sorted({r.label for r in dataset.records if r.label is not None})
    if len(labels) < 2:
        raise ValueError("CASIA-WebFace needs at least two labeled identities")
    label_map = {label: i for i, label in enumerate(labels)}
    train_indices, val_indices = image_split(dataset, args.validation_fraction, args.seed)
    LOG.info("Indexed %d records, %d labeled records, %d classes; split %d train / %d validation images", len(dataset), len(dataset) - dataset.unlabeled_records, len(labels), len(train_indices), len(val_indices))
    train_ds = make_tf_dataset(dataset, train_indices, args.batch_size, True, args.seed, workers=args.workers, label_map=label_map)
    val_ds = make_tf_dataset(dataset, val_indices, args.batch_size, False, args.seed, shuffle=False, workers=args.workers, label_map=label_map)

    run_name = args.run_name or datetime.now().strftime("run-%Y%m%d-%H%M%S")
    run_dir = Path(args.checkpoint_dir) / run_name
    if run_dir.exists() and not args.resume:
        raise FileExistsError(f"Run directory already exists; choose another --run-name or resume it: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    with tf.device(device):
        if args.backbone == "iresnet50":
            model = build_embedding_model(args.embedding_dim, input_size=112)
        else:
            model = build_model(args.embedding_dim, args.width, blocks=tuple(args.blocks))
        head = ArcFaceHead(len(labels), args.embedding_dim, args.margin, args.scale, name="arcface")
        head(model(tf.zeros((1, 112, 112, 3)), training=False), tf.zeros((1,), tf.int32))
        schedule = tf.keras.optimizers.schedules.ExponentialDecay(args.learning_rate, decay_steps=max(1, int(np.ceil(len(train_indices) / args.batch_size)) * 5), decay_rate=0.5, staircase=True)
        base_optimizer = tf.keras.optimizers.AdamW(learning_rate=schedule, weight_decay=args.weight_decay)
        optimizer = tf.keras.mixed_precision.LossScaleOptimizer(base_optimizer) if mixed else base_optimizer
        epoch_var = tf.Variable(0, dtype=tf.int64, trainable=False, name="epoch")
        best_val = tf.Variable(float("inf"), dtype=tf.float32, trainable=False, name="best_validation_loss")
        patience_var = tf.Variable(0, dtype=tf.int32, trainable=False, name="early_stopping_wait")
        checkpoint = tf.train.Checkpoint(model=model, arcface=head, optimizer=optimizer, epoch=epoch_var, best_val=best_val, patience=patience_var)
        latest_manager = tf.train.CheckpointManager(checkpoint, str(run_dir / "latest"), max_to_keep=3)
        best_manager = tf.train.CheckpointManager(checkpoint, str(run_dir / "best"), max_to_keep=1)
        if args.resume:
            restore_path = args.resume if args.resume not in ("latest", "best") else (latest_manager.latest_checkpoint if args.resume == "latest" else best_manager.latest_checkpoint)
            if not restore_path:
                raise FileNotFoundError(f"No {args.resume} checkpoint found in {run_dir}")
            checkpoint.restore(restore_path).expect_partial()
            LOG.info("Resumed checkpoint %s at epoch %d", restore_path, int(epoch_var.numpy()))

        history_path = run_dir / "history.json"
        history = json.loads(history_path.read_text()) if history_path.is_file() else []
        hardware = {"python": sys.version.split()[0], "tensorflow": tf.__version__, "platform": platform.platform(), "device": device, "gpus": [d.name for d in gpus], "cpu_count": __import__("os").cpu_count()}
        (run_dir / "run_config.json").write_text(json.dumps({"args": vars(args) | {"dataset": str(args.dataset), "checkpoint_dir": str(args.checkpoint_dir)}, "classes": len(labels), "train_images": int(len(train_indices)), "validation_images": int(len(val_indices)), "hardware": hardware}, indent=2))
        LOG.info("Hardware: %s", hardware)
        try:
            for epoch in range(int(epoch_var.numpy()), args.epochs):
                train_metrics = _epoch(model, head, train_ds, optimizer, mixed)
                val_metrics = _epoch(model, head, val_ds)
                epoch_var.assign(epoch + 1)
                row = {"epoch": epoch + 1, "train": train_metrics, "validation": val_metrics, "learning_rate": float(base_optimizer.learning_rate.numpy()) if hasattr(base_optimizer.learning_rate, "numpy") else float(schedule(optimizer.iterations).numpy())}
                history.append(row)
                history_path.write_text(json.dumps(history, indent=2))
                LOG.info("epoch %d/%d train loss %.4f acc %.4f; val loss %.4f acc %.4f", epoch + 1, args.epochs, train_metrics["loss"], train_metrics["accuracy"], val_metrics["loss"], val_metrics["accuracy"])
                if val_metrics["loss"] < float(best_val.numpy()):
                    best_val.assign(val_metrics["loss"])
                    patience_var.assign(0)
                    best_manager.save(checkpoint_number=epoch + 1)
                else:
                    patience_var.assign_add(1)
                    if int(patience_var.numpy()) >= args.patience:
                        latest_manager.save(checkpoint_number=epoch + 1)
                        LOG.info("Early stopping after %d epochs without validation improvement", args.patience)
                        break
                latest_manager.save(checkpoint_number=epoch + 1)
        except KeyboardInterrupt:
            LOG.warning("Interrupted; writing latest recovery checkpoint")
            latest_manager.save(checkpoint_number=int(epoch_var.numpy()))
        latest_model_path = run_dir / "latest" / "latest_model.keras"
        model.save(latest_model_path)
        if best_manager.latest_checkpoint:
            checkpoint.restore(best_manager.latest_checkpoint).expect_partial()
            model.save(run_dir / "best" / "best_model.keras")
        return run_dir


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("datasets/original/faces_webface_112x112"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--embedding-dim", type=int, default=512)
    p.add_argument("--backbone", choices=("iresnet50", "legacy"), default="iresnet50", help="IResNet50 from scratch (default) or the preserved legacy residual model")
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--scale", type=float, default=64.0)
    p.add_argument("--width", type=float, default=0.5)
    p.add_argument("--blocks", type=int, nargs=4, default=(1, 1, 1, 1), metavar=("S1", "S2", "S3", "S4"), help="residual blocks per stage")
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/recognition"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    p.add_argument("--resume", default=None, help="checkpoint prefix, or latest/best within this run")
    p.add_argument("--run-name", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--mixed-precision", action="store_true")
    return p


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    print(f"Training run: {train(args)}")


if __name__ == "__main__":
    main()
