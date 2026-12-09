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
from typing import Optional, Dict, Any, Tuple, Union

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


def absolute_to_grid_targets(
    batch_targets: tf.Tensor,
    return_stats: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, int]]]:
    """Convert loader targets (B, MAX_FACES, 5) → grid targets (B, G, G, 5)."""
    boxes = batch_targets.numpy()[..., 1:5]
    return batch_encode_targets(boxes, return_stats=return_stats)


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


def save_training_records(
    history: Dict[str, list],
    target_diagnostics: Dict[str, Any],
    history_json_path: Path,
    history_csv_path: Path,
    diagnostics_path: Path,
) -> None:
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    import csv
    with open(history_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "val_loss", "lr"])
        writer.writeheader()
        for i in range(len(history["loss"])):
            writer.writerow({
                "epoch": i + 1,
                "loss": history["loss"][i],
                "val_loss": history["val_loss"][i],
                "lr": history["lr"][i],
            })

    with open(diagnostics_path, "w", encoding="utf-8") as f:
        json.dump(target_diagnostics, f, indent=2)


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

    latest_model_path = config.LATEST_MODEL_DIR / "latest.keras"
    best_model_path = config.BEST_MODEL_DIR / "best.keras"
    state_dir = config.LATEST_MODEL_DIR / "training_state"
    history_json_path = (
        config.TRAINING_HISTORY_DIR / "corrected_training_history.json"
    )
    history_csv_path = (
        config.TRAINING_HISTORY_DIR / "corrected_training_history.csv"
    )
    diagnostics_path = (
        config.TRAINING_HISTORY_DIR / "corrected_target_diagnostics.json"
    )

    model = build_face_detector()
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    optimizer.build(model.trainable_variables)
    loss_fn = get_detection_loss()
    epoch_state = tf.Variable(0, dtype=tf.int64, trainable=False, name="epoch")
    best_val_state = tf.Variable(
        float("inf"), dtype=tf.float32, trainable=False, name="best_val_loss"
    )
    early_stop_state = tf.Variable(
        0, dtype=tf.int64, trainable=False, name="early_stop_wait"
    )
    lr_wait_state = tf.Variable(
        0, dtype=tf.int64, trainable=False, name="lr_wait"
    )
    checkpoint = tf.train.Checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epoch_state,
        best_val_loss=best_val_state,
        early_stop_wait=early_stop_state,
        lr_wait=lr_wait_state,
    )
    checkpoint_manager = tf.train.CheckpointManager(
        checkpoint, str(state_dir), max_to_keep=3
    )

    if resume:
        if checkpoint_manager.latest_checkpoint is None:
            raise FileNotFoundError(
                f"No resumable optimizer/epoch state exists in {state_dir}. "
                "Legacy .keras checkpoints do not contain this training loop's "
                "optimizer and epoch state; start a new corrected run instead."
            )
        status = checkpoint.restore(checkpoint_manager.latest_checkpoint)
        status.assert_existing_objects_matched()
        start_epoch = int(epoch_state.numpy())
        best_val_loss = float(best_val_state.numpy())
        early_stop_wait = int(early_stop_state.numpy())
        lr_wait = int(lr_wait_state.numpy())
        lr = float(optimizer.learning_rate.numpy())
        if history_json_path.is_file():
            with open(history_json_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        else:
            history = {"loss": [], "val_loss": [], "lr": []}
        history = {
            key: values[:start_epoch]
            for key, values in history.items()
        }
        if diagnostics_path.is_file():
            with open(diagnostics_path, "r", encoding="utf-8") as f:
                target_diagnostics = json.load(f)
        else:
            target_diagnostics = {"epochs": []}
        target_diagnostics["epochs"] = [
            item for item in target_diagnostics.get("epochs", [])
            if item["epoch"] <= start_epoch
        ]
        logger.info(
            "Resumed optimizer/model at epoch %d (best val_loss=%.4f, lr=%.4g)",
            start_epoch, best_val_loss, lr,
        )
    else:
        if (
            checkpoint_manager.latest_checkpoint is not None
            or latest_model_path.exists()
            or best_model_path.exists()
        ):
            raise FileExistsError(
                "Corrected checkpoints already exist. Use --resume to continue "
                "the saved run; existing checkpoint files are never overwritten "
                "by a fresh run."
            )
        start_epoch = 0
        best_val_loss = float("inf")
        early_stop_wait = 0
        lr_wait = 0
        lr = learning_rate
        history: Dict[str, list] = {"loss": [], "val_loss": [], "lr": []}
        target_diagnostics = {"epochs": []}
        logger.info("Built new model (%s parameters)", f"{model.count_params():,}")

    target_diagnostics["face_annotations_dropped_due_to_max_faces"] = 0
    target_diagnostics["target_capacity_note"] = (
        "All annotation boxes are retained; multiple faces assigned to one "
        "grid cell are reduced to one deterministic largest-face target."
    )

    for epoch in range(start_epoch + 1, epochs + 1):
        t0 = time.time()

        train_losses = []
        train_target_counts = {
            "positive_grid_cells": 0,
            "negative_grid_cells": 0,
            "face_annotations_dropped_due_to_grid_collisions": 0,
        }
        for images, targets in train_ds:
            grid_targets, batch_stats = absolute_to_grid_targets(
                targets, return_stats=True
            )
            for key in train_target_counts:
                train_target_counts[key] += batch_stats[key]
            loss = _train_step_graph(
                model,
                images,
                tf.constant(grid_targets, dtype=tf.float32),
                optimizer,
                loss_fn,
            )
            train_losses.append(loss)
        avg_train = float(np.mean(train_losses)) if train_losses else float("nan")

        val_losses = []
        val_target_counts = {
            "positive_grid_cells": 0,
            "negative_grid_cells": 0,
            "face_annotations_dropped_due_to_grid_collisions": 0,
        }
        for images, targets in val_ds:
            grid_targets, batch_stats = absolute_to_grid_targets(
                targets, return_stats=True
            )
            for key in val_target_counts:
                val_target_counts[key] += batch_stats[key]
            loss = _val_step_graph(
                model,
                images,
                tf.constant(grid_targets, dtype=tf.float32),
                loss_fn,
            )
            val_losses.append(loss)
        avg_val = float(np.mean(val_losses)) if val_losses else float("nan")

        history["loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["lr"].append(lr)
        target_diagnostics["epochs"].append({
            "epoch": epoch,
            "train": train_target_counts,
            "validation": val_target_counts,
        })

        elapsed = time.time() - t0
        logger.info(
            "Epoch %d/%d  train_loss=%.4f  val_loss=%.4f  lr=%.4g  (%.1fs)",
            epoch, epochs, avg_train, avg_val, lr, elapsed,
        )

        save_model(model, latest_model_path)

        if np.isfinite(avg_val) and avg_val < best_val_loss:
            best_val_loss = avg_val
            early_stop_wait = 0
            lr_wait = 0
            save_model(model, best_model_path)
            logger.info("  → New best model (val_loss=%.4f)", best_val_loss)
        else:
            early_stop_wait += 1
            lr_wait += 1

        if lr_wait >= config.REDUCE_LR_PATIENCE and lr > config.MIN_LEARNING_RATE:
            lr = max(lr * config.REDUCE_LR_FACTOR, config.MIN_LEARNING_RATE)
            optimizer.learning_rate.assign(lr)
            logger.info("  → Reduced learning rate to %.4g", lr)
            lr_wait = 0

        epoch_state.assign(epoch)
        best_val_state.assign(best_val_loss)
        early_stop_state.assign(early_stop_wait)
        lr_wait_state.assign(lr_wait)
        save_training_records(
            history,
            target_diagnostics,
            history_json_path,
            history_csv_path,
            diagnostics_path,
        )
        checkpoint_manager.save(checkpoint_number=epoch)

        if early_stop_wait >= config.EARLY_STOPPING_PATIENCE:
            logger.info("Early stopping triggered (patience=%d)", config.EARLY_STOPPING_PATIENCE)
            break

    save_training_records(
        history,
        target_diagnostics,
        history_json_path,
        history_csv_path,
        diagnostics_path,
    )
    plot_loss_curves(
        history, config.TRAINING_HISTORY_DIR / "corrected_loss_curve.png"
    )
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