"""
Stage 4 – Training Pipeline
===========================
Usage:
    python -m src.training.train
    python -m src.training.train --epochs 10 --batch-size 2 --subset 200
    python -m src.training.train --resume
    python -m src.training.train --dataset combined --epochs 30 --batch-size 2
    python -m src.training.train --dataset combined --resume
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
from src.data.dataset_loader import (
    get_source_dataset,
    get_training_dataset,
    get_validation_dataset,
)
from src.models.face_detector import build_face_detector, batch_encode_targets
from src.losses.detection_loss import get_detection_loss
from src.preprocessing.prepare_dataset import split_statistics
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
        writer = csv.DictWriter(f, fieldnames=["epoch", *history.keys()])
        writer.writeheader()
        for i in range(len(history["loss"])):
            writer.writerow(
                {"epoch": i + 1, **{k: v[i] for k, v in history.items()}}
            )

    with open(diagnostics_path, "w", encoding="utf-8") as f:
        json.dump(target_diagnostics, f, indent=2)


def _history_keys(dataset: str) -> list:
    keys = ["loss", "val_loss", "lr"]
    if dataset == "combined":
        keys += ["val_wider_loss", "val_aflw_loss"]
    elif dataset == "aflw2000":
        keys += ["val_aflw_loss"]
    return keys


def train(
    epochs: int = config.NUM_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    train_subset: Optional[int] = config.TRAIN_SUBSET_SIZE,
    val_subset: Optional[int] = config.VAL_SUBSET_SIZE,
    resume: bool = False,
    dataset: str = "wider",
    sampling: str = config.SAMPLING_STRATEGY,
    aflw_weight: float = config.AFLW_SAMPLING_WEIGHT,
    wider_val_weight: float = config.CHECKPOINT_WIDER_WEIGHT,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    dataset="wider" behaves exactly as before. "combined" and "aflw2000" write
    to their own directories; run_name adds a subfolder (e.g. a smoke test).
    For those two, train_subset/val_subset are per source (None = everything).
    """
    if dataset not in ("wider", "combined", "aflw2000"):
        raise ValueError(f"Unknown dataset: {dataset}")
    if not 0.0 <= wider_val_weight <= 1.0:
        raise ValueError("wider_val_weight must be between 0 and 1")
    config.ensure_dirs()
    tf.keras.utils.set_random_seed(config.SEED)

    logger.info("=" * 60)
    logger.info("FaceTrack Stage 4 – Training")
    logger.info("  epochs=%d  batch_size=%d  lr=%.4g", epochs, batch_size, learning_rate)
    logger.info("  train_subset=%s  val_subset=%s", train_subset, val_subset)
    logger.info("=" * 60)

    train_source = None
    data_info: Dict[str, Any] = {}
    if dataset == "wider":
        train_ds = get_training_dataset(batch_size=batch_size, subset_size=train_subset)
        val_sets = {"val": get_validation_dataset(batch_size=batch_size, subset_size=val_subset)}
        latest_dir, best_dir = config.LATEST_MODEL_DIR, config.BEST_MODEL_DIR
        history_dir, prefix = config.TRAINING_HISTORY_DIR, "corrected_"
    else:
        root = (config.COMBINED_CHECKPOINT_DIR if dataset == "combined"
                else config.AFLW_CHECKPOINT_DIR)
        if run_name:
            root = root / run_name
        latest_dir, best_dir = root / "latest_model", root / "best_model"
        history_dir, prefix = root / "training_history", ""

        train_source = get_source_dataset(
            dataset, "train", train_subset, sampling, aflw_weight
        )
        train_ds = train_source.build(batch_size=batch_size, shuffle=True, augment=True)
        splits = ["val_wider", "val_aflw"] if dataset == "combined" else ["val_aflw"]
        val_data = {name: get_source_dataset(dataset, name, val_subset) for name in splits}
        val_sets = {
            name: d.build(batch_size=batch_size, shuffle=False, augment=False)
            for name, d in val_data.items()
        }
        data_info = {
            "train_samples": train_source.source_counts(),
            "val_samples": {name: len(d) for name, d in val_data.items()},
            "sampling": sampling,
            "aflw_weight": aflw_weight if sampling == "weighted" else None,
            "wider_val_weight": wider_val_weight if dataset == "combined" else None,
        }
        logger.info("Data: %s", data_info)

    latest_model_path = latest_dir / "latest.keras"
    best_model_path = best_dir / "best.keras"
    best_wider_path = best_dir / "best_wider.keras"
    state_dir = latest_dir / "training_state"
    history_json_path = history_dir / f"{prefix}training_history.json"
    history_csv_path = history_dir / f"{prefix}training_history.csv"
    diagnostics_path = history_dir / f"{prefix}target_diagnostics.json"
    run_config_path = history_dir / "run_config.json"

    if resume and dataset != "wider" and run_config_path.is_file():
        with open(run_config_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved != data_info:
            raise ValueError(
                "Resume settings differ from the saved run.\n"
                f"  saved  : {saved}\n  current: {data_info}\n"
                "Use the same --sampling/--subset options and prepared data."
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
    extra_state: Dict[str, tf.Variable] = {}
    best_wider_state = tf.Variable(
        float("inf"), dtype=tf.float32, trainable=False, name="best_wider_loss"
    )
    if dataset == "combined":
        extra_state["best_wider_loss"] = best_wider_state
    checkpoint = tf.train.Checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epoch_state,
        best_val_loss=best_val_state,
        early_stop_wait=early_stop_state,
        lr_wait=lr_wait_state,
        **extra_state,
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
            history = {key: [] for key in _history_keys(dataset)}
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
        history: Dict[str, list] = {key: [] for key in _history_keys(dataset)}
        if dataset != "wider":
            history_dir.mkdir(parents=True, exist_ok=True)
            with open(run_config_path, "w", encoding="utf-8") as f:
                json.dump(data_info, f, indent=2)
        target_diagnostics = {"epochs": []}
        logger.info("Built new model (%s parameters)", f"{model.count_params():,}")

    target_diagnostics["face_annotations_dropped_due_to_max_faces"] = 0
    target_diagnostics["target_capacity_note"] = (
        "All annotation boxes are retained; multiple faces assigned to one "
        "grid cell are reduced to one deterministic largest-face target."
    )

    history_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch + 1, epochs + 1):
        if train_source is not None:
            train_source.epoch = epoch
            # What this epoch draws from each source (before augmentation).
            drawn = [train_source.samples[i] for i in train_source.epoch_indices(epoch)]
            per_source = split_statistics(drawn)
            for source, row in per_source.items():
                logger.info(
                    "  train %s: samples=%d (%.1f%%) faces=%d encoded=%d dropped=%d (%.1f%%)",
                    source, row["images"], 100 * row["images"] / len(drawn),
                    row["ground_truth_faces"], row["encoded_faces"],
                    row["dropped_faces"], 100 * row["collision_rate"],
                )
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

        split_losses: Dict[str, float] = {}
        split_counts: Dict[str, Dict[str, int]] = {}
        for split_name, val_ds in val_sets.items():
            val_losses = []
            batch_sizes = []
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
                batch_sizes.append(int(images.shape[0]))
            split_losses[split_name] = (
                float(np.mean(val_losses)) if val_losses else float("nan")
            )
            if dataset != "wider":
                # Weight by batch size so a short last batch does not count extra.
                split_losses[split_name] = float(np.average(
                    [float(v) for v in val_losses], weights=batch_sizes))
                kept = val_target_counts["positive_grid_cells"]
                dropped = val_target_counts["face_annotations_dropped_due_to_grid_collisions"]
                val_target_counts.update(
                    ground_truth_faces=kept + dropped,
                    encoded_faces=kept,
                    dropped_faces=dropped,
                    collision_rate=dropped / (kept + dropped) if kept + dropped else 0.0,
                )
            split_counts[split_name] = val_target_counts

        # Checkpoint-selection score (also drives LR reduction / early stopping).
        if dataset == "combined":
            avg_val = (
                wider_val_weight * split_losses["val_wider"]
                + (1.0 - wider_val_weight) * split_losses["val_aflw"]
            )
        else:
            avg_val = next(iter(split_losses.values()))

        history["loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["lr"].append(lr)
        epoch_record = {"epoch": epoch, "train": train_target_counts}
        if dataset == "wider":
            epoch_record["validation"] = split_counts["val"]
        else:
            for split_name, value in split_losses.items():
                history[f"{split_name}_loss"].append(value)
                epoch_record[split_name] = split_counts[split_name]
            logger.info(
                "  validation: %s",
                "  ".join(f"{k}_loss={v:.4f}" for k, v in split_losses.items()),
            )
            epoch_record["train_by_source"] = per_source
        target_diagnostics["epochs"].append(epoch_record)

        elapsed = time.time() - t0
        if dataset != "wider":
            column = history.setdefault("epoch_seconds", [])
            column.extend([None] * (len(history["loss"]) - 1 - len(column)))
            column.append(round(elapsed, 2))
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

        if dataset == "combined":
            wider_loss = split_losses["val_wider"]
            if np.isfinite(wider_loss) and wider_loss < float(best_wider_state.numpy()):
                best_wider_state.assign(wider_loss)
                save_model(model, best_wider_path)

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
    plot_loss_curves(history, history_dir / f"{prefix}loss_curve.png")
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
    parser.add_argument("--dataset", choices=["wider", "combined", "aflw2000"], default="wider")
    parser.add_argument("--sampling", choices=["natural", "balanced", "weighted"],
                        default=config.SAMPLING_STRATEGY)
    parser.add_argument("--aflw-weight", type=float, default=config.AFLW_SAMPLING_WEIGHT)
    parser.add_argument("--wider-val-weight", type=float,
                        default=config.CHECKPOINT_WIDER_WEIGHT)
    parser.add_argument("--run-name", type=str, default=None,
                        help="combined/aflw2000: separate output subfolder")
    args = parser.parse_args()

    train_subset = args.subset or args.train_subset
    val_subset = args.subset or args.val_subset
    if args.dataset == "wider":
        train_subset = train_subset or config.TRAIN_SUBSET_SIZE
        val_subset = val_subset or config.VAL_SUBSET_SIZE

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        train_subset=train_subset,
        val_subset=val_subset,
        resume=args.resume,
        dataset=args.dataset,
        sampling=args.sampling,
        aflw_weight=args.aflw_weight,
        wider_val_weight=args.wider_val_weight,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
