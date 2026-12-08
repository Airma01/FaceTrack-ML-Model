"""
Stage 5 – Model Evaluation
==========================
Usage:
    python -m src.evaluation.evaluate
    python -m src.evaluation.evaluate --checkpoint checkpoints/best_model/best.keras
    python -m src.evaluation.evaluate --subset 50 --conf 0.5
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
import tensorflow as tf
import cv2

import config
from src.data.dataset_loader import FaceDetectionDataset
from src.models.face_detector import decode_predictions, nms
from src.evaluation.metrics import (
    match_predictions,
    compute_precision_recall_f1,
    compute_average_precision,
    compute_ap_range,
)
from src.losses.detection_loss import DetectionLoss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("evaluate")


def load_best_model(checkpoint: Optional[Path] = None) -> tf.keras.Model:
    path = checkpoint or (config.BEST_MODEL_DIR / "best.keras")
    if not path.is_file():
        path = config.LATEST_MODEL_DIR / "latest.keras"
    if not path.is_file():
        raise FileNotFoundError(
            f"No checkpoint found at {config.BEST_MODEL_DIR / 'best.keras'} "
            f"or {config.LATEST_MODEL_DIR / 'latest.keras'}.\n"
            "Train the model first:  python -m src.training.train"
        )
    custom = {"DetectionLoss": DetectionLoss}
    model = tf.keras.models.load_model(str(path), custom_objects=custom, compile=False)
    logger.info("Loaded checkpoint: %s", path)
    return model


def run_inference(
    model: tf.keras.Model,
    dataset: FaceDetectionDataset,
    conf_threshold: float = config.CONFIDENCE_THRESHOLD,
    nms_threshold: float = config.NMS_IOU_THRESHOLD,
    batch_size: int = config.BATCH_SIZE,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    ds = dataset.build(batch_size=batch_size, shuffle=False, augment=False)

    all_preds: List[np.ndarray] = []
    all_gts: List[np.ndarray] = []
    all_images: List[np.ndarray] = []

    first_batch = True
    for images, targets in ds:
        preds_raw = model.predict(images, verbose=0)

        if first_batch:
            obj = preds_raw[..., 0]
            confs = 1.0 / (1.0 + np.exp(-np.clip(obj, -50, 50)))
            logger.info(
                "Raw objectness logits: min=%.4f max=%.4f mean=%.4f",
                float(obj.min()), float(obj.max()), float(obj.mean()),
            )
            logger.info(
                "Sigmoid confidences:   min=%.4f max=%.4f mean=%.4f",
                float(confs.min()), float(confs.max()), float(confs.mean()),
            )
            logger.info(
                "Cells above conf=%.2f: %d / %d",
                conf_threshold, int((confs >= conf_threshold).sum()), confs.size,
            )
            mean_w = float(np.exp(float(np.clip(preds_raw[..., 3].mean(), -5, 2))) * config.INPUT_SIZE)
            mean_h = float(np.exp(float(np.clip(preds_raw[..., 4].mean(), -5, 2))) * config.INPUT_SIZE)
            logger.info(
                "Mean decoded box size from raw tw/th: w≈%.1f h≈%.1f (image=%d)",
                mean_w, mean_h, config.INPUT_SIZE,
            )
            first_batch = False

        decoded = decode_predictions(preds_raw, conf_threshold=conf_threshold)

        imgs_np = images.numpy()
        tgts_np = targets.numpy()

        for b in range(imgs_np.shape[0]):
            boxes = nms(decoded[b], iou_threshold=nms_threshold)
            all_preds.append(boxes)

            gt = tgts_np[b]
            valid = gt[:, 0] > 0.5
            gt_boxes = gt[valid, 1:5]
            all_gts.append(gt_boxes)

            img_u8 = (np.clip(imgs_np[b], 0, 1) * 255).astype(np.uint8)
            all_images.append(img_u8)

    return all_preds, all_gts, all_images


def compute_metrics(
    all_preds: List[np.ndarray],
    all_gts: List[np.ndarray],
    iou_threshold: float = config.IOU_EVALUATION_THRESHOLD,
):
    total_tp = total_fp = total_fn = 0
    all_matched_ious: List[float] = []

    for preds, gts in zip(all_preds, all_gts):
        tp, fp, fn, ious = match_predictions(preds, gts, iou_threshold=iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_matched_ious.extend(ious)

    precision, recall, f1 = compute_precision_recall_f1(total_tp, total_fp, total_fn)
    ap50, prec_curve, rec_curve = compute_average_precision(
        all_preds, all_gts, iou_threshold=0.5
    )
    ap_range = compute_ap_range(all_preds, all_gts, iou_thresholds=config.IOU_THRESHOLDS_AP)

    mean_iou = float(np.mean(all_matched_ious)) if all_matched_ious else 0.0

    report = {
        "num_images": len(all_gts),
        "num_ground_truth_faces": sum(len(g) for g in all_gts),
        "num_predicted_faces": sum(len(p) for p in all_preds),
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "AP50": ap50,
        "AP50:95": ap_range.get("AP50:95", 0.0),
        "mean_iou_matched": mean_iou,
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "nms_iou_threshold": config.NMS_IOU_THRESHOLD,
        "iou_evaluation_threshold": iou_threshold,
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "per_threshold_ap": {k: v for k, v in ap_range.items() if k.startswith("AP")},
    }
    return report, prec_curve, rec_curve


def draw_boxes(image, boxes, color, label_prefix="", is_gt=False):
    img = image.copy()
    for row in boxes:
        x, y, w, h = row[:4]
        if w <= 0 or h <= 0:
            continue
        pt1 = (int(x), int(y))
        pt2 = (int(x + w), int(y + h))
        cv2.rectangle(img, pt1, pt2, color, 2)
        if not is_gt and len(row) >= 5:
            cv2.putText(
                img, f"{label_prefix}{row[4]:.2f}",
                (pt1[0], max(0, pt1[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA,
            )
    return img


def save_sample_predictions(all_images, all_preds, all_gts, out_dir, max_samples=12):
    out_dir.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(all_images)))
    indices.sort(key=lambda i: -len(all_gts[i]))
    indices = indices[:max_samples]

    for rank, idx in enumerate(indices):
        vis = draw_boxes(all_images[idx], all_gts[idx], color=(0, 200, 0), is_gt=True)
        vis = draw_boxes(vis, all_preds[idx], color=(0, 0, 255))
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_dir / f"sample_{rank:02d}.jpg"), vis_bgr)
    logger.info("Saved %d sample images → %s", len(indices), out_dir)


def plot_pr_curve(precisions, recalls, out_path, ap50):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.plot(recalls, precisions, "b-", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve (AP50 = {ap50:.3f})")
    plt.xlim(0, 1.05)
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    logger.info("Saved PR curve → %s", out_path)


def evaluate(
    checkpoint: Optional[Path] = None,
    subset_size: Optional[int] = config.VAL_SUBSET_SIZE,
    conf_threshold: float = config.CONFIDENCE_THRESHOLD,
    nms_threshold: float = config.NMS_IOU_THRESHOLD,
    batch_size: int = config.BATCH_SIZE,
) -> Dict[str, Any]:
    config.ensure_dirs()

    logger.info("=" * 60)
    logger.info("FaceTrack Stage 5 – Evaluation")
    logger.info("=" * 60)

    model = load_best_model(checkpoint)

    val_data = FaceDetectionDataset(
        json_path=config.PROCESSED_VAL_JSON,
        images_root=config.WIDER_VAL_IMAGES,
        training=False,
        subset_size=subset_size,
    )

    logger.info("Running inference on %d validation images ...", len(val_data))
    all_preds, all_gts, all_images = run_inference(
        model, val_data,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
        batch_size=batch_size,
    )

    report, prec_curve, rec_curve = compute_metrics(
        all_preds, all_gts, iou_threshold=config.IOU_EVALUATION_THRESHOLD
    )
    report["confidence_threshold"] = conf_threshold
    report["nms_iou_threshold"] = nms_threshold

    report_path = config.EVALUATION_DIR / "evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved evaluation report → %s", report_path)

    import csv
    csv_path = config.EVALUATION_DIR / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in report.items():
            if not isinstance(v, dict):
                writer.writerow([k, v])

    plot_pr_curve(
        prec_curve, rec_curve,
        config.EVALUATION_DIR / "precision_recall_curve.png",
        report["AP50"],
    )

    save_sample_predictions(
        all_images, all_preds, all_gts,
        config.SAMPLE_PREDICTIONS_DIR,
        max_samples=12,
    )

    print("\n========== Evaluation Summary ==========")
    print(f"  Images          : {report['num_images']}")
    print(f"  GT faces         : {report['num_ground_truth_faces']}")
    print(f"  Predicted faces  : {report['num_predicted_faces']}")
    print(f"  TP / FP / FN     : {report['true_positives']} / {report['false_positives']} / {report['false_negatives']}")
    print(f"  Precision        : {report['precision']:.4f}")
    print(f"  Recall           : {report['recall']:.4f}")
    print(f"  F1-score         : {report['f1_score']:.4f}")
    print(f"  AP50             : {report['AP50']:.4f}")
    print(f"  AP50:95          : {report['AP50:95']:.4f}")
    print(f"  Mean IoU (matched): {report['mean_iou_matched']:.4f}")
    print("========================================\n")

    return report


def main():
    parser = argparse.ArgumentParser(description="FaceTrack Stage 5 – Evaluate")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--conf", type=float, default=config.CONFIDENCE_THRESHOLD)
    parser.add_argument("--nms", type=float, default=config.NMS_IOU_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else None
    evaluate(
        checkpoint=ckpt,
        subset_size=args.subset or config.VAL_SUBSET_SIZE,
        conf_threshold=args.conf,
        nms_threshold=args.nms,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()