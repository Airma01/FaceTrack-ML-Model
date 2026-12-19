#!/usr/bin/env python3
"""
Diagnose objectness behaviour of a trained FaceTrack checkpoint.

Usage
-----
    python -m src.scripts.diagnose_objectness
    python -m src.scripts.diagnose_objectness --checkpoint checkpoints/corrected/best_model/best.keras
    python -m src.scripts.diagnose_objectness --image path/to/photo.jpg
    python -m src.scripts.diagnose_objectness --synthetic   # generate no-face / one-face / multi-face tests

Reports for every tested image:
  - raw objectness logits  (min / max / mean / median / std)
  - objectness probabilities after sigmoid
  - number of cells above several confidence thresholds
  - number of boxes before and after NMS
  - confidence histogram
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf

import config
from src.losses.detection_loss import DetectionLoss
from src.models.face_detector import decode_predictions, nms


def load_model(checkpoint: Optional[Path] = None) -> tf.keras.Model:
    candidates = []
    if checkpoint is not None:
        candidates.append(checkpoint)
    candidates.extend([
        config.BEST_MODEL_DIR / "best.keras",
        config.LATEST_MODEL_DIR / "latest.keras",
        config.LEGACY_BEST_MODEL_DIR / "best.keras",
        config.LEGACY_LATEST_MODEL_DIR / "latest.keras",
    ])
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            "No checkpoint found. Pass --checkpoint or train a model first."
        )
    model = tf.keras.models.load_model(
        str(path),
        custom_objects={"DetectionLoss": DetectionLoss},
        compile=False,
    )
    print(f"[INFO] Loaded: {path}")
    return model


def preprocess(image_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (config.INPUT_SIZE, config.INPUT_SIZE))
    return (resized.astype(np.float32) / 255.0)[np.newaxis, ...]


def analyse_predictions(
    preds: np.ndarray,
    conf_threshold: float = 0.3,
    nms_threshold: float = 0.45,
) -> dict:
    """preds shape (1, G, G, 5)."""
    logits = preds[0, ..., 0].ravel()
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

    thresholds = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]
    cells_above = {t: int(np.sum(probs >= t)) for t in thresholds}

    decoded = decode_predictions(preds, conf_threshold=conf_threshold)[0]
    after_nms = nms(decoded, iou_threshold=nms_threshold)

    return {
        "logits_min": float(logits.min()),
        "logits_max": float(logits.max()),
        "logits_mean": float(logits.mean()),
        "logits_median": float(np.median(logits)),
        "logits_std": float(logits.std()),
        "probs_min": float(probs.min()),
        "probs_max": float(probs.max()),
        "probs_mean": float(probs.mean()),
        "probs_median": float(np.median(probs)),
        "cells_above": cells_above,
        "positive_cells_at_0.5": cells_above[0.5],
        "negative_cells_at_0.5": config.GRID_SIZE ** 2 - cells_above[0.5],
        "boxes_before_nms": len(decoded),
        "boxes_after_nms": len(after_nms),
        "confidences_before_nms": decoded[:, 4].tolist() if len(decoded) else [],
        "confidences_after_nms": after_nms[:, 4].tolist() if len(after_nms) else [],
    }


def print_report(name: str, stats: dict) -> None:
    print("\n" + "=" * 70)
    print(f"  {name}")
    print("=" * 70)
    print(f"  Objectness logits : min={stats['logits_min']:+.3f}  "
          f"max={stats['logits_max']:+.3f}  mean={stats['logits_mean']:+.3f}  "
          f"median={stats['logits_median']:+.3f}  std={stats['logits_std']:.3f}")
    print(f"  Objectness probs  : min={stats['probs_min']:.4f}  "
          f"max={stats['probs_max']:.4f}  mean={stats['probs_mean']:.4f}  "
          f"median={stats['probs_median']:.4f}")
    print(f"  Cells ≥ threshold : ", end="")
    for t, n in stats["cells_above"].items():
        print(f"{t}:{n}  ", end="")
    print()
    print(f"  Positive cells (p≥0.5) : {stats['positive_cells_at_0.5']}")
    print(f"  Negative cells (p<0.5) : {stats['negative_cells_at_0.5']}")
    print(f"  Boxes before NMS       : {stats['boxes_before_nms']}")
    print(f"  Boxes after  NMS       : {stats['boxes_after_nms']}")
    if stats["confidences_after_nms"]:
        confs = np.array(stats["confidences_after_nms"])
        print(f"  Conf after NMS         : "
              f"min={confs.min():.3f} max={confs.max():.3f} mean={confs.mean():.3f}")


def make_synthetic_images() -> List[Tuple[str, np.ndarray]]:
    """Generate simple test images (no real faces needed)."""
    h = w = config.INPUT_SIZE
    images = []

    # 1. Empty (uniform gray)
    empty = np.full((h, w, 3), 128, dtype=np.uint8)
    images.append(("synthetic_no_face", empty))

    # 2. One bright blob (rough “face”)
    one = empty.copy()
    cv2.rectangle(one, (120, 100), (200, 200), (200, 180, 160), -1)
    cv2.circle(one, (145, 130), 8, (30, 30, 30), -1)
    cv2.circle(one, (175, 130), 8, (30, 30, 30), -1)
    images.append(("synthetic_one_face", one))

    # 3. Several blobs
    multi = empty.copy()
    for cx, cy in [(80, 80), (200, 90), (140, 200), (250, 220)]:
        cv2.rectangle(multi, (cx - 25, cy - 30), (cx + 25, cy + 30), (190, 170, 150), -1)
    images.append(("synthetic_multi_face", multi))

    # 4. Small blobs
    small = empty.copy()
    for cx, cy in [(50, 50), (100, 60), (180, 40)]:
        cv2.rectangle(small, (cx - 8, cy - 10), (cx + 8, cy + 10), (200, 180, 160), -1)
    images.append(("synthetic_small_faces", small))

    return images


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose FaceTrack objectness")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--image", type=Path, default=None, help="Single image path")
    parser.add_argument("--synthetic", action="store_true",
                        help="Run synthetic no/one/multi face tests")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--nms", type=float, default=0.45)
    args = parser.parse_args()

    try:
        model = load_model(args.checkpoint)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    # Warm-up
    _ = model.predict(np.zeros((1, config.INPUT_SIZE, config.INPUT_SIZE, 3), np.float32), verbose=0)

    cases: List[Tuple[str, np.ndarray]] = []

    if args.image is not None:
        img = cv2.imread(str(args.image))
        if img is None:
            print(f"[ERROR] Cannot read image: {args.image}", file=sys.stderr)
            sys.exit(1)
        cases.append((args.image.name, img))

    if args.synthetic or not cases:
        cases.extend(make_synthetic_images())

    for name, img in cases:
        inp = preprocess(img)
        preds = model.predict(inp, verbose=0)
        stats = analyse_predictions(preds, conf_threshold=args.conf, nms_threshold=args.nms)
        print_report(name, stats)

    print("\n[INFO] Diagnosis complete.")


if __name__ == "__main__":
    main()
