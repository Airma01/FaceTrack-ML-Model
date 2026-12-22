"""
Training Callbacks
"""

from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger,
    Callback,
)

import config


class HistoryTracker(Callback):
    def __init__(self):
        super().__init__()
        self.history: Dict[str, List[float]] = {
            "loss": [],
            "val_loss": [],
            "lr": [],
        }

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None):
        logs = logs or {}
        self.history["loss"].append(float(logs.get("loss", np.nan)))
        self.history["val_loss"].append(float(logs.get("val_loss", np.nan)))
        try:
            lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        except Exception:
            lr = float(logs.get("lr", np.nan))
        self.history["lr"].append(lr)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

    def save_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self.history.keys())
        n = len(self.history["loss"])
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch"] + keys)
            writer.writeheader()
            for i in range(n):
                row = {"epoch": i + 1}
                for k in keys:
                    row[k] = self.history[k][i] if i < len(self.history[k]) else ""
                writer.writerow(row)


def build_callbacks(
    best_model_path: Path = None,
    latest_model_path: Path = None,
    csv_path: Path = None,
) -> List[Callback]:
    config.ensure_dirs()
    if best_model_path is None:
        best_model_path = config.BEST_MODEL_DIR / "best.keras"
    if latest_model_path is None:
        latest_model_path = config.LATEST_MODEL_DIR / "latest.keras"
    if csv_path is None:
        csv_path = config.TRAINING_HISTORY_DIR / "training_history.csv"

    return [
        ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(latest_model_path),
            monitor="val_loss",
            save_best_only=False,
            save_weights_only=False,
            verbose=0,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.MIN_LEARNING_RATE,
            verbose=1,
        ),
        CSVLogger(str(csv_path), append=False),
        HistoryTracker(),
    ]


def plot_loss_curves(history: Dict[str, List[float]], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("loss", [])) + 1)

    plt.figure(figsize=(8, 5))
    if history.get("loss"):
        plt.plot(epochs, history["loss"], "b-o", label="Train loss", markersize=4)
    if history.get("val_loss"):
        plt.plot(epochs, history["val_loss"], "r-o", label="Val loss", markersize=4)
    for key, label, style in (
        ("val_wider_loss", "WIDER val loss", "g--s"),
        ("val_aflw_loss", "AFLW2000 val loss", "m--^"),
    ):
        if history.get(key):
            plt.plot(epochs, history[key], style, label=label, markersize=4)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Saved loss curve → {out_path}")