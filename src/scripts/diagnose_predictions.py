#!/usr/bin/env python3
"""
Diagnostic script for zero-detection debugging.
Does NOT retrain. Inspects raw outputs, decoding, confidence, and coordinates.

Usage (from repo root):
    python scripts/diagnose_predictions.py
    python scripts/diagnose_predictions.py --checkpoint checkpoints/best_model/best.keras
    python scripts/diagnose_predictions.py --conf 0.5 --num-images 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from src.models.face_detector import (
    decode_predictions,
    nms,
    encode_boxes_to_grid,
)
from src.evaluation.metrics import box_iou, match_predictions
from src.losses.detection_loss import DetectionLoss


def load_model(checkpoint: Path | None):
    import tensorflow as tf

    path = checkpoint or (config.BEST_MODEL_DIR / "best.keras")
    if not path.is_file():
        path = config.LATEST_MODEL_DIR / "latest.keras"
    if not path.is_file():
        print("ERROR: No checkpoint found. Train first or pass --checkpoint.")
        sys.exit(1)
    model = tf.keras.models.load_model(
        str(path), custom_objects={"DetectionLoss": DetectionLoss}, compile=False
    )
    print(f"Loaded: {path}")
    return model


def test_encode_decode_roundtrip():
    print("\n" + "=" * 60)
    print("TEST 1: Encode ↔ Decode roundtrip (known box)")
    print("=" * 60)

    gt = np.array([[80.0, 100.0, 60.0, 70.0]], dtype=np.float32)
    grid = encode_boxes_to_grid(gt)
    pos = np.argwhere(grid[..., 0] > 0.5)
    print(f"  GT box: x={gt[0,0]}, y={gt[0,1]}, w={gt[0,2]}, h={gt[0,3]}")
    print(f"  Positive cells: {len(pos)} → {pos.tolist()}")
    if len(pos) == 0:
        print("  FAIL: no positive cell assigned")
        return

    r, c = pos[0]
    print(
        f"  Encoded cell ({r},{c}): obj={grid[r,c,0]:.3f} "
        f"tx={grid[r,c,1]:.3f} ty={grid[r,c,2]:.3f} "
        f"tw={grid[r,c,3]:.3f} th={grid[r,c,4]:.3f}"
    )

    decoded = decode_predictions(grid[np.newaxis], conf_threshold=0.0)[0]
    print(f"  Decoded boxes: {len(decoded)}")
    if len(decoded):
        d = decoded[0]
        print(
            f"  Decoded: x={d[0]:.2f} y={d[1]:.2f} "
            f"w={d[2]:.2f} h={d[3]:.2f} conf={d[4]:.3f}"
        )
        iou = box_iou(gt[0], d)
        print(f"  IoU(GT, decoded) = {iou:.4f}  (should be ~1.0)")
        print("  PASS: roundtrip OK" if iou > 0.99 else "  FAIL: roundtrip drift")


def test_iou_known():
    print("\n" + "=" * 60)
    print("TEST 2: IoU with known values")
    print("=" * 60)
    a = np.array([0.0, 0.0, 100.0, 100.0])
    b = np.array([0.0, 0.0, 100.0, 100.0])
    print(f"  Identical boxes IoU = {box_iou(a,b):.4f} (expect 1.0)")
    b2 = np.array([50.0, 50.0, 100.0, 100.0])
    print(f"  Partial overlap IoU = {box_iou(a,b2):.4f} (expect ~0.1429)")
    b3 = np.array([200.0, 200.0, 50.0, 50.0])
    print(f"  No overlap IoU = {box_iou(a,b3):.4f} (expect 0.0)")
    print("  PASS (manual check values above)")


def test_nms_independent():
    print("\n" + "=" * 60)
    print("TEST 3: NMS independent")
    print("=" * 60)
    boxes = np.array([
        [10, 10, 50, 50, 0.9],
        [15, 15, 50, 50, 0.8],
        [200, 200, 30, 30, 0.7],
    ], dtype=np.float32)
    kept = nms(boxes, iou_threshold=0.3, max_detections=50)
    print(f"  Input: 3 boxes → after NMS: {len(kept)} (expect 2)")
    print(f"  Kept confs: {kept[:, 4].tolist()}")
    print("  PASS" if len(kept) == 2 else "  FAIL")


def diagnose_model(model, num_images: int, conf: float, batch_size: int = 2):
    from src.data.dataset_loader import FaceDetectionDataset

    print("\n" + "=" * 60)
    print("TEST 4: Raw model outputs on validation images")
    print("=" * 60)

    if not config.PROCESSED_VAL_JSON.is_file():
        print("  SKIP: no processed val JSON. Run Stage 1 first.")
        return

    val = FaceDetectionDataset(
        json_path=config.PROCESSED_VAL_JSON,
        images_root=config.WIDER_VAL_IMAGES,
        training=False,
        subset_size=num_images,
    )
    ds = val.build(batch_size=batch_size, shuffle=False, augment=False)

    all_obj_logits = []
    all_w = []
    all_h = []
    n_raw_boxes = 0
    n_after_nms = 0
    n_gt = 0

    for images, targets in ds:
        preds = model.predict(images, verbose=0)
        B = preds.shape[0]

        obj_logits = preds[..., 0]
        all_obj_logits.append(obj_logits.ravel())

        confs = 1.0 / (1.0 + np.exp(-np.clip(obj_logits, -50, 50)))
        print(
            f"\n  Batch objectness logit: "
            f"min={obj_logits.min():.4f} max={obj_logits.max():.4f} mean={obj_logits.mean():.4f}"
        )
        print(
            f"  Batch confidence (sigmoid): "
            f"min={confs.min():.4f} max={confs.max():.4f} mean={confs.mean():.4f}"
        )
        print(f"  Cells with conf >= {conf}: {(confs >= conf).sum()} / {confs.size}")
        print(f"  Cells with conf >= 0.5: {(confs >= 0.5).sum()} / {confs.size}")
        print(f"  Cells with conf >= 0.7: {(confs >= 0.7).sum()} / {confs.size}")

        print(
            f"  Raw tx mean={preds[...,1].mean():.4f} ty mean={preds[...,2].mean():.4f}"
        )
        print(
            f"  Raw tw mean={preds[...,3].mean():.4f} th mean={preds[...,4].mean():.4f}"
        )
        mean_w = float(np.exp(float(np.clip(preds[..., 3].mean(), -5, 2))) * config.INPUT_SIZE)
        mean_h = float(np.exp(float(np.clip(preds[..., 4].mean(), -5, 2))) * config.INPUT_SIZE)
        print(
            f"  Decoded size from mean tw/th: "
            f"w≈{mean_w:.1f} h≈{mean_h:.1f} (image={config.INPUT_SIZE})"
        )

        decoded = decode_predictions(preds, conf_threshold=conf)
        for b in range(B):
            raw_boxes = decoded[b]
            n_raw_boxes += len(raw_boxes)
            if len(raw_boxes):
                all_w.append(raw_boxes[:, 2])
                all_h.append(raw_boxes[:, 3])

            kept = nms(raw_boxes, iou_threshold=config.NMS_IOU_THRESHOLD)
            n_after_nms += len(kept)

            gt = targets[b].numpy()
            valid = gt[:, 0] > 0.5
            gt_boxes = gt[valid, 1:5]
            n_gt += len(gt_boxes)

            if b == 0:
                print(f"\n  --- Image 0 detail ---")
                print(f"  GT faces: {len(gt_boxes)}")
                if len(gt_boxes):
                    print(f"  GT box[0]: {gt_boxes[0]}")
                    print(
                        f"  GT w range "
                        f"[{gt_boxes[:,2].min():.1f}, {gt_boxes[:,2].max():.1f}]"
                    )
                print(f"  Pred boxes before NMS: {len(raw_boxes)}")
                print(f"  Pred boxes after NMS:  {len(kept)}")
                if len(raw_boxes):
                    print(
                        f"  Pred w range "
                        f"[{raw_boxes[:,2].min():.1f}, {raw_boxes[:,2].max():.1f}]"
                    )
                    print(
                        f"  Pred conf range "
                        f"[{raw_boxes[:,4].min():.3f}, {raw_boxes[:,4].max():.3f}]"
                    )
                    if len(gt_boxes) and len(kept):
                        ious = [box_iou(kept[i], gt_boxes[0]) for i in range(len(kept))]
                        print(f"  Best IoU vs GT[0]: {max(ious):.4f}")
                        tp, fp, fn, _ = match_predictions(kept, gt_boxes, 0.5)
                        print(f"  Match @0.5: TP={tp} FP={fp} FN={fn}")

    print("\n" + "-" * 40)
    print("AGGREGATE")
    print(f"  GT faces total:     {n_gt}")
    print(f"  Pred before NMS:    {n_raw_boxes}")
    print(f"  Pred after NMS:     {n_after_nms}")
    if all_obj_logits:
        logits = np.concatenate(all_obj_logits)
        print(
            f"  All obj logits: "
            f"min={logits.min():.4f} max={logits.max():.4f} mean={logits.mean():.4f}"
        )
        sig = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
        print(
            f"  All confidences:  "
            f"min={sig.min():.4f} max={sig.max():.4f} mean={sig.mean():.4f}"
        )
    if all_w:
        w = np.concatenate(all_w)
        h = np.concatenate(all_h)
        print(f"  Pred widths:  min={w.min():.1f} max={w.max():.1f} mean={w.mean():.1f}")
        print(f"  Pred heights: min={h.min():.1f} max={h.max():.1f} mean={h.mean():.1f}")

    print("\nINTERPRETATION GUIDE:")
    print("  - conf mean ≈ 0.5 and logits mean ≈ 0 → model has NOT learned objectness yet.")
    print("  - pred w/h mean ≈ 320 → box offsets near 0 (untrained) → huge boxes → IoU≈0.")
    print("  - 10000 preds on 200 images = 50/image = MAX_DETECTIONS (all cells fire).")
    print("  - Fix: train longer / more data; raise --conf only reduces FP, does not create TP.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--num-images", type=int, default=4)
    args = parser.parse_args()

    test_encode_decode_roundtrip()
    test_iou_known()
    test_nms_independent()

    ckpt = Path(args.checkpoint) if args.checkpoint else None
    try:
        model = load_model(ckpt)
        diagnose_model(model, num_images=args.num_images, conf=args.conf)
    except Exception as e:
        print(f"\nModel diagnosis skipped: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()