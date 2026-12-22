"""
Stage 5 – Model Evaluation
==========================
Usage:
    python -m src.evaluation.evaluate
    python -m src.evaluation.evaluate --checkpoint checkpoints/best_model/best.keras
    python -m src.evaluation.evaluate --subset 50 --conf 0.5
    python -m src.evaluation.evaluate --dataset val_aflw --checkpoint PATH --tag combined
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
from src.data.dataset_loader import FaceDetectionDataset, get_source_dataset
from src.models.face_detector import batch_encode_targets, decode_predictions, nms
from src.evaluation.metrics import (
    match_predictions,
    compute_precision_recall_f1,
    compute_average_precision,
    compute_ap_range,
    evaluate_size_bucket,
    SIZE_BUCKETS,
)
from src.losses.detection_loss import DetectionLoss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("evaluate")


def named_checkpoints() -> Dict[str, Path]:
    """Shortcuts for --model."""
    combined = config.COMBINED_CHECKPOINT_DIR
    return {
        "wider-best": config.BEST_MODEL_DIR / "best.keras",
        "wider-latest": config.LATEST_MODEL_DIR / "latest.keras",
        "legacy-best": config.LEGACY_BEST_MODEL_DIR / "best.keras",
        "legacy-latest": config.LEGACY_LATEST_MODEL_DIR / "latest.keras",
        "combined-best": combined / "best_model" / "best.keras",
        "combined-best-wider": combined / "best_model" / "best_wider.keras",
        "combined-latest": combined / "latest_model" / "latest.keras",
    }


def check_evaluation_request(checkpoint: Optional[Path], dataset: str) -> None:
    """Stop requests that would silently use, or overwrite, the WIDER baseline."""
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if dataset != "wider":
        if checkpoint is None:
            raise ValueError(f"--dataset {dataset} needs --model or --checkpoint")
        return
    if checkpoint is not None:
        parents = checkpoint.resolve().parents
        for root in (config.COMBINED_CHECKPOINT_DIR, config.AFLW_CHECKPOINT_DIR):
            if root.resolve() in parents:
                raise ValueError(
                    "--dataset wider writes the WIDER-only report. Use "
                    "--dataset val_wider for this checkpoint."
                )


def resolve_checkpoint(checkpoint: Optional[Path] = None) -> Path:
    candidates = (
        [checkpoint]
        if checkpoint is not None
        else [
            config.BEST_MODEL_DIR / "best.keras",
            config.LATEST_MODEL_DIR / "latest.keras",
            config.LEGACY_BEST_MODEL_DIR / "best.keras",
            config.LEGACY_LATEST_MODEL_DIR / "latest.keras",
        ]
    )
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            "No checkpoint found in the corrected or legacy checkpoint directories.\n"
            "Train the model first:  python -m src.training.train"
        )
    return path


def load_best_model(checkpoint: Optional[Path] = None) -> tf.keras.Model:
    path = resolve_checkpoint(checkpoint)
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
    max_images_kept: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
    ds = dataset.build(batch_size=batch_size, shuffle=False, augment=False)

    all_preds: List[np.ndarray] = []
    all_gts: List[np.ndarray] = []
    all_images: List[np.ndarray] = []
    objectness_logits: List[np.ndarray] = []
    confidences: List[np.ndarray] = []
    predicted_widths: List[np.ndarray] = []
    predicted_heights: List[np.ndarray] = []
    ground_truth_widths: List[np.ndarray] = []
    ground_truth_heights: List[np.ndarray] = []
    total_valid_decoded = 0
    total_above_confidence_before_nms = 0
    total_after_nms = 0
    positive_grid_cells = 0
    negative_grid_cells = 0
    collision_drops = 0

    first_batch = True
    for images, targets in ds:
        preds_raw = model.predict(images, verbose=0)
        obj = preds_raw[..., 0]
        confs = 1.0 / (1.0 + np.exp(-np.clip(obj, -50, 50)))
        objectness_logits.append(obj.reshape(-1))
        confidences.append(confs.reshape(-1))

        if first_batch:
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
            mean_w = float(
                np.exp(float(np.clip(preds_raw[..., 3].mean(), -20, 20)))
                * config.INPUT_SIZE
            )
            mean_h = float(
                np.exp(float(np.clip(preds_raw[..., 4].mean(), -20, 20)))
                * config.INPUT_SIZE
            )
            logger.info(
                "Mean decoded box size from raw tw/th: w≈%.1f h≈%.1f (image=%d)",
                mean_w, mean_h, config.INPUT_SIZE,
            )
            first_batch = False

        # AP uses every decoded cell (after NMS/max-detection handling), not
        # detections removed by the display/operating confidence threshold.
        decoded = decode_predictions(preds_raw, conf_threshold=0.0)

        imgs_np = images.numpy()
        tgts_np = targets.numpy()
        _, target_stats = batch_encode_targets(
            tgts_np[..., 1:5], return_stats=True
        )
        positive_grid_cells += target_stats["positive_grid_cells"]
        negative_grid_cells += target_stats["negative_grid_cells"]
        collision_drops += target_stats[
            "face_annotations_dropped_due_to_grid_collisions"
        ]

        for b in range(imgs_np.shape[0]):
            boxes_before_nms = decoded[b]
            total_valid_decoded += len(boxes_before_nms)
            total_above_confidence_before_nms += int(
                np.count_nonzero(boxes_before_nms[:, 4] >= conf_threshold)
            )
            if len(boxes_before_nms):
                predicted_widths.append(boxes_before_nms[:, 2])
                predicted_heights.append(boxes_before_nms[:, 3])
            boxes = nms(boxes_before_nms, iou_threshold=nms_threshold)
            total_after_nms += len(boxes)
            all_preds.append(boxes)

            gt = tgts_np[b]
            valid = gt[:, 0] > 0.5
            gt_boxes = gt[valid, 1:5]
            all_gts.append(gt_boxes)
            if len(gt_boxes):
                ground_truth_widths.append(gt_boxes[:, 2])
                ground_truth_heights.append(gt_boxes[:, 3])

            if max_images_kept is None or len(all_images) < max_images_kept:
                img_u8 = (np.clip(imgs_np[b], 0, 1) * 255).astype(np.uint8)
                all_images.append(img_u8)

    def distribution(parts: List[np.ndarray]) -> Dict[str, Any]:
        values = np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32)
        if not values.size:
            return {"count": 0}
        return {
            "count": int(values.size),
            "min": float(np.min(values)),
            "p10": float(np.percentile(values, 10)),
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "p90": float(np.percentile(values, 90)),
            "max": float(np.max(values)),
        }

    confidence_values = (
        np.concatenate(confidences) if confidences else np.zeros((0,), dtype=np.float32)
    )
    diagnostics = {
        "positive_grid_cells": positive_grid_cells,
        "negative_grid_cells": negative_grid_cells,
        "face_annotations_dropped_due_to_grid_collisions": collision_drops,
        "face_annotations_dropped_due_to_max_faces": 0,
        "images_over_configured_face_capacity":
            dataset.images_over_configured_face_capacity,
        "annotations_over_configured_face_capacity":
            dataset.annotations_over_configured_face_capacity,
        "objectness_logits": distribution(objectness_logits),
        "confidence_after_sigmoid": distribution(confidences),
        "cells_at_or_above_confidence_threshold": int(
            np.count_nonzero(confidence_values >= conf_threshold)
        ),
        "confidence_threshold": conf_threshold,
        "predicted_box_widths_before_nms_pixels": distribution(predicted_widths),
        "predicted_box_heights_before_nms_pixels": distribution(predicted_heights),
        "ground_truth_box_widths_pixels": distribution(ground_truth_widths),
        "ground_truth_box_heights_pixels": distribution(ground_truth_heights),
        "valid_decoded_boxes_before_nms": total_valid_decoded,
        "valid_decoded_boxes_above_confidence_before_nms":
            total_above_confidence_before_nms,
        "detections_after_nms_and_max_limit": total_after_nms,
        "max_detections_per_image": config.MAX_DETECTIONS_PER_IMAGE,
    }
    return all_preds, all_gts, all_images, diagnostics


def compute_metrics(
    all_preds: List[np.ndarray],
    all_gts: List[np.ndarray],
    iou_threshold: float = config.IOU_EVALUATION_THRESHOLD,
    confidence_threshold: Optional[float] = None,
):
    if len(all_preds) != len(all_gts):
        raise ValueError(
            "Predictions and ground truth must contain the same number of images."
        )
    total_tp = total_fp = total_fn = 0
    all_matched_ious: List[float] = []
    operating_point_preds = []

    for preds, gts in zip(all_preds, all_gts):
        if confidence_threshold is None:
            operating_preds = preds
        else:
            operating_preds = preds[preds[:, 4] >= confidence_threshold]
        operating_point_preds.append(operating_preds)
        tp, fp, fn, ious = match_predictions(
            operating_preds, gts, iou_threshold=iou_threshold
        )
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
        "num_predicted_faces": sum(len(p) for p in operating_point_preds),
        "num_detections_used_for_ap": sum(len(p) for p in all_preds),
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "AP50": ap50,
        "AP50:95": ap_range.get("AP50:95", 0.0),
        "mean_iou_matched": mean_iou,
        "confidence_threshold": confidence_threshold,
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
    dataset: str = "wider",
    tag: Optional[str] = None,
) -> Dict[str, Any]:
    """
    dataset="wider" is the original behaviour. "val_wider" / "val_aflw" use the
    combined validation files and write to results/evaluation/combined/<tag>/.
    """
    check_evaluation_request(checkpoint, dataset)
    config.ensure_dirs()

    logger.info("=" * 60)
    logger.info("FaceTrack Stage 5 – Evaluation")
    logger.info("=" * 60)

    checkpoint_used = resolve_checkpoint(checkpoint)
    model = load_best_model(checkpoint_used)

    if dataset == "wider":
        out_dir = config.CORRECTED_EVALUATION_DIR
        samples_dir = config.CORRECTED_SAMPLE_PREDICTIONS_DIR
        max_images_kept = None
        val_data = FaceDetectionDataset(
            json_path=config.PROCESSED_VAL_JSON,
            images_root=config.WIDER_VAL_IMAGES,
            training=False,
            subset_size=subset_size,
        )
    else:
        name = tag or f"{checkpoint_used.parent.parent.name}_{checkpoint_used.stem}"
        out_dir = config.COMBINED_EVALUATION_DIR / name / dataset
        samples_dir = out_dir / "sample_predictions"
        out_dir.mkdir(parents=True, exist_ok=True)
        max_images_kept = 100  # limits RAM use; sample pictures come from these
        val_data = get_source_dataset("combined", dataset, subset_size)

    logger.info("Running inference on %d validation images ...", len(val_data))
    all_preds, all_gts, all_images, diagnostics = run_inference(
        model, val_data,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
        batch_size=batch_size,
        max_images_kept=max_images_kept,
    )

    report, prec_curve, rec_curve = compute_metrics(
        all_preds,
        all_gts,
        iou_threshold=config.IOU_EVALUATION_THRESHOLD,
        confidence_threshold=conf_threshold,
    )
    report["diagnostics"] = diagnostics
    matched_conf = []
    for preds, gts in zip(all_preds, all_gts):
        shown = preds[preds[:, 4] >= conf_threshold]
        matched_conf.extend(shown[:, 4].tolist())
    report["mean_detection_confidence"] = (
        float(np.mean(matched_conf)) if matched_conf else 0.0
    )
    report["by_face_size"] = {
        name: evaluate_size_bucket(all_preds, all_gts, low, high, conf_threshold)
        for name, (low, high) in SIZE_BUCKETS.items()
    }
    report["checkpoint"] = str(checkpoint_used)
    report["confidence_threshold"] = conf_threshold
    report["nms_iou_threshold"] = nms_threshold

    report_path = out_dir / "evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved evaluation report → %s", report_path)

    import csv
    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in report.items():
            if not isinstance(v, dict):
                writer.writerow([k, v])

    plot_pr_curve(
        prec_curve, rec_curve,
        out_dir / "precision_recall_curve.png",
        report["AP50"],
    )

    display_preds = [
        preds[preds[:, 4] >= conf_threshold] for preds in all_preds
    ]
    kept = len(all_images)
    save_sample_predictions(
        all_images, display_preds[:kept], all_gts[:kept],
        samples_dir,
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
    print("  By face size (longest side at input resolution):")
    for name, row in report["by_face_size"].items():
        if row["faces"]:
            print(f"    {name:<17} faces={row['faces']:<6} recall={row['recall']:.4f} AP50={row['AP50']:.4f}")
    print("========================================\n")

    return report


def main():
    parser = argparse.ArgumentParser(description="FaceTrack Stage 5 – Evaluate")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--checkpoint", type=str, default=None)
    which.add_argument("--model", choices=sorted(named_checkpoints()), default=None)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--conf", type=float, default=config.CONFIDENCE_THRESHOLD)
    parser.add_argument("--nms", type=float, default=config.NMS_IOU_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--dataset", choices=["wider", "val_wider", "val_aflw"], default="wider")
    parser.add_argument("--tag", type=str, default=None, help="name of the model being evaluated")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else None
    if args.model:
        ckpt = named_checkpoints()[args.model]
    evaluate(
        checkpoint=ckpt,
        subset_size=args.subset or (
            config.VAL_SUBSET_SIZE if args.dataset == "wider" else None
        ),
        conf_threshold=args.conf,
        nms_threshold=args.nms,
        batch_size=args.batch_size,
        dataset=args.dataset,
        tag=args.tag or args.model,
    )


if __name__ == "__main__":
    main()