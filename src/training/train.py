"""
Stage 4 – Training Pipeline
===========================
Usage:
    python -m src.training.train
    python -m src.training.train --epochs 10 --batch-size 2 --subset 200
    python -m src.training.train --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import tensorflow as tf

import config
from src.data.dataset_loader import get_training_dataset, get_validation_dataset
from src.models.face_detector import build_face_detector, batch_encode_targets
from src.losses.detection_loss import get_detection_loss
from src.training.callbacks import plot_loss_curves

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train")


def absolute_to_grid_targets(batch_targets: tf.Tensor) -> np.ndarray:
    """Convert loader targets (B, MAX_FACES, 5) → grid targets (B, G, G, 5)."""
    boxes = batch_targets.numpy()[..., 1:5]
    return batch_encode_targets(boxes)


@tf.function
def _train_step_graph(model, images, grid_targets, optimizer, loss_fn):
    with tf.GradientTape() as tape:
        preds = model(images, training=True)
        loss = loss_fn(grid_targets, preds)
    grads = tape.gradient(loss, model.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, 5.0)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss


@tf.function
def _val_step_graph(model, images, grid_targets, loss_fn):
    preds = model(images, training=False)
    loss = loss_fn(grid_targets, preds)
    return loss


def train_step(model, images, batch_targets, optimizer, loss_fn) -> float:
    grid_targets = tf.constant(absolute_to_grid_targets(batch_targets), dtype=tf.float32)
    loss = _train_step_graph(model, images, grid_targets, optimizer, loss_fn)
    return float(loss)


def val_step(model, images, batch_targets, loss_fn) -> float:
    grid_targets = tf.constant(absolute_to_grid_targets(batch_targets), dtype=tf.float32)
    loss = _val_step_graph(model, images, grid_targets, loss_fn)
    return float(loss)


def save_model(model: tf.keras.Model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    logger.info("Saved model → %s", path)


def load_model(path: Path) -> tf.keras.Model:
    from src.losses.detection_loss import DetectionLoss
    custom = {"DetectionLoss": DetectionLoss}
    model = tf.keras.models.load_model(str(path), custom_objects=custom, compile=False)
    logger.info("Loaded model ← %s", path)
    return model


def train(
    epochs: int = config.NUM_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    train_subset: Optional[int] = config.TRAIN_SUBSET_SIZE,
    val_subset: Optional[int] = config.VAL_SUBSET_SIZE,
    resume: bool = False,
) -> Dict[str, Any]:
    config.ensure_dirs()
    tf.keras.utils.set_random_seed(config.SEED)

    logger.info("=" * 60)
    logger.info("FaceTrack Stage 4 – Training")
    logger.info("  epochs=%d  batch_size=%d  lr=%.4g", epochs, batch_size, learning_rate)
    logger.info("  train_subset=%s  val_subset=%s", train_subset, val_subset)
    logger.info("=" * 60)

    train_ds = get_training_dataset(batch_size=batch_size, subset_size=train_subset)
    val_ds = get_validation_dataset(batch_size=batch_size, subset_size=val_subset)

    if resume and (config.LATEST_MODEL_DIR / "latest.keras").is_file():
        model = load_model(config.LATEST_MODEL_DIR / "latest.keras")
    else:
        model = build_face_detector()
        logger.info("Built new model (%s parameters)", f"{model.count_params():,}")

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    loss_fn = get_detection_loss()

    history: Dict[str, list] = {"loss": [], "val_loss": [], "lr": []}
    best_val_loss = float("inf")
    patience_counter = 0
    lr = learning_rate

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_losses = []
        for images, targets in train_ds:
            loss = train_step(model, images, targets, optimizer, loss_fn)
            train_losses.append(loss)
        avg_train = float(np.mean(train_losses)) if train_losses else float("nan")

        val_losses = []
        for images, targets in val_ds:
            loss = val_step(model, images, targets, loss_fn)
            val_losses.append(loss)
        avg_val = float(np.mean(val_losses)) if val_losses else float("nan")

        history["loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["lr"].append(lr)

        elapsed = time.time() - t0
        logger.info(
            "Epoch %d/%d  train_loss=%.4f  val_loss=%.4f  lr=%.4g  (%.1fs)",
            epoch, epochs, avg_train, avg_val, lr, elapsed,
        )

        save_model(model, config.LATEST_MODEL_DIR / "latest.keras")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            save_model(model, config.BEST_MODEL_DIR / "best.keras")
            logger.info("  → New best model (val_loss=%.4f)", best_val_loss)
        else:
            patience_counter += 1

        if patience_counter >= config.REDUCE_LR_PATIENCE and lr > config.MIN_LEARNING_RATE:
            lr = max(lr * config.REDUCE_LR_FACTOR, config.MIN_LEARNING_RATE)
            optimizer.learning_rate.assign(lr)
            logger.info("  → Reduced learning rate to %.4g", lr)
            patience_counter = 0

        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            logger.info("Early stopping triggered (patience=%d)", config.EARLY_STOPPING_PATIENCE)
            break

    hist_json = config.TRAINING_HISTORY_DIR / "training_history.json"
    hist_csv = config.TRAINING_HISTORY_DIR / "training_history.csv"
    with open(hist_json, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    import csv
    with open(hist_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "val_loss", "lr"])
        writer.writeheader()
        for i in range(len(history["loss"])):
            writer.writerow({
                "epoch": i + 1,
                "loss": history["loss"][i],
                "val_loss": history["val_loss"][i],
                "lr": history["lr"][i],
            })

    plot_loss_curves(history, config.TRAINING_HISTORY_DIR / "loss_curve.png")
    logger.info("Training finished. Best val_loss=%.4f", best_val_loss)
    return history


def main():
    parser = argparse.ArgumentParser(description="FaceTrack Stage 4 – Train")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--train-subset", type=int, default=None)
    parser.add_argument("--val-subset", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    train_subset = args.subset or args.train_subset or config.TRAIN_SUBSET_SIZE
    val_subset = args.subset or args.val_subset or config.VAL_SUBSET_SIZE

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        train_subset=train_subset,
        val_subset=val_subset,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()