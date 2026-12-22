"""
Object Detection Metrics
========================
IoU, matching, Precision, Recall, F1, AP50, AP50:95.
Single class: FACE.
"""

from __future__ import annotations

from typing import List, Tuple, Dict
import numpy as np


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU between two boxes in [x, y, w, h] format."""
    ax1, ay1, aw, ah = box_a[:4]
    bx1, by1, bw, bh = box_b[:4]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, aw) * max(0.0, ah)
    area_b = max(0.0, bw) * max(0.0, bh)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def match_predictions(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int, List[float]]:
    """
    Match predictions to ground-truth for one image.
    pred_boxes : (N, 5)  [x, y, w, h, confidence]
    gt_boxes   : (M, 4)  [x, y, w, h]
    Returns: tp, fp, fn, matched_ious
    """
    n_pred = pred_boxes.shape[0]
    n_gt = gt_boxes.shape[0]

    if n_gt == 0:
        return 0, n_pred, 0, []
    if n_pred == 0:
        return 0, 0, n_gt, []

    order = np.argsort(-pred_boxes[:, 4])
    preds = pred_boxes[order]

    gt_matched = np.zeros(n_gt, dtype=bool)
    tp = 0
    fp = 0
    matched_ious: List[float] = []

    for i in range(n_pred):
        best_iou = 0.0
        best_j = -1
        for j in range(n_gt):
            if gt_matched[j]:
                continue
            iou = box_iou(preds[i], gt_boxes[j])
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_threshold and best_j >= 0:
            tp += 1
            gt_matched[best_j] = True
            matched_ious.append(best_iou)
        else:
            fp += 1

    fn = int(n_gt - gt_matched.sum())
    return tp, fp, fn, matched_ious


def compute_precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def compute_average_precision(
    all_pred_boxes: List[np.ndarray],
    all_gt_boxes: List[np.ndarray],
    iou_threshold: float = 0.5,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Continuous area-under-PR-curve AP."""
    if len(all_pred_boxes) != len(all_gt_boxes):
        raise ValueError(
            "Predictions and ground truth must contain the same number of images."
        )

    records = []
    n_gt_total = 0
    for img_idx, (preds, gts) in enumerate(zip(all_pred_boxes, all_gt_boxes)):
        n_gt_total += len(gts)
        for p_idx in range(len(preds)):
            confidence = float(preds[p_idx, 4])
            if not np.isfinite(confidence):
                raise ValueError("Prediction confidence scores must be finite.")
            records.append((confidence, img_idx, p_idx))

    if n_gt_total == 0:
        return 0.0, np.array([0.0]), np.array([0.0])

    records.sort(key=lambda r: (-r[0], r[1], r[2]))

    gt_matched = [np.zeros(len(gts), dtype=bool) for gts in all_gt_boxes]
    tps = []
    fps = []

    for conf, img_idx, p_idx in records:
        pred = all_pred_boxes[img_idx][p_idx]
        gts = all_gt_boxes[img_idx]
        best_iou = 0.0
        best_j = -1
        for j in range(len(gts)):
            if gt_matched[img_idx][j]:
                continue
            iou = box_iou(pred, gts[j])
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_threshold and best_j >= 0:
            gt_matched[img_idx][best_j] = True
            tps.append(1)
            fps.append(0)
        else:
            tps.append(0)
            fps.append(1)

    tps = np.array(tps, dtype=np.float64)
    fps = np.array(fps, dtype=np.float64)
    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recalls = cum_tp / n_gt_total
    precisions = cum_tp / (cum_tp + cum_fp + 1e-12)

    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    ap = 0.0
    for i in range(1, len(mrec)):
        ap += (mrec[i] - mrec[i - 1]) * mpre[i]

    return float(ap), precisions, recalls


def compute_ap_range(
    all_pred_boxes: List[np.ndarray],
    all_gt_boxes: List[np.ndarray],
    iou_thresholds: tuple = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
) -> Dict[str, float]:
    results = {}
    aps = []
    for thr in iou_thresholds:
        ap, _, _ = compute_average_precision(all_pred_boxes, all_gt_boxes, iou_threshold=thr)
        key = f"AP{int(thr * 100):02d}"
        results[key] = ap
        aps.append(ap)
    results["AP50:95"] = float(np.mean(aps)) if aps else 0.0
    results["AP50"] = results.get("AP50", 0.0)
    return results

SIZE_BUCKETS = {
    # longest box side in pixels at network input size: [low, high)
    "under_16px": (0.0, 16.0),
    "16_to_32px": (16.0, 32.0),
    "small_under_32px": (0.0, 32.0),
    "32_to_96px": (32.0, 96.0),
    "96px_and_up": (96.0, float("inf")),
}


def evaluate_size_bucket(
    all_pred_boxes: List[np.ndarray],
    all_gt_boxes: List[np.ndarray],
    low: float,
    high: float,
    confidence_threshold: float,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Recall and AP for faces in one size range.

    COCO-style: faces outside the range are ignored (a detection matching one is
    neither TP nor FP), and unmatched detections outside the range are ignored.
    """
    records = []  # (confidence, is_tp)
    n_gt = 0
    for preds, gts in zip(all_pred_boxes, all_gt_boxes):
        side = np.maximum(gts[:, 2], gts[:, 3]) if len(gts) else np.zeros(0)
        inside = (side >= low) & (side < high)
        n_gt += int(inside.sum())
        matched = np.zeros(len(gts), dtype=bool)
        for i in np.argsort(-preds[:, 4], kind="stable"):
            pred = preds[i]
            best = {True: (0.0, -1), False: (0.0, -1)}
            for j in range(len(gts)):
                if matched[j]:
                    continue
                iou = box_iou(pred, gts[j])
                key = bool(inside[j])
                if iou > best[key][0]:
                    best[key] = (iou, j)
            if best[True][0] >= iou_threshold:
                matched[best[True][1]] = True
                records.append((float(pred[4]), 1))
            elif best[False][0] >= iou_threshold:
                matched[best[False][1]] = True
            elif low <= max(pred[2], pred[3]) < high:
                records.append((float(pred[4]), 0))

    if n_gt == 0:
        return {"faces": 0}
    records.sort(key=lambda r: -r[0])
    hits = np.array([r[1] for r in records], dtype=np.float64)
    confs = np.array([r[0] for r in records], dtype=np.float64)
    tp = np.cumsum(hits)
    recall = tp / n_gt
    precision = tp / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = float(np.sum(np.diff(np.concatenate(([0.0], recall))) * envelope))
    at_conf = hits[confs >= confidence_threshold]
    true_conf = confs[(confs >= confidence_threshold) & (hits == 1)]
    return {
        "faces": n_gt,
        "AP50": ap,
        "recall": float(at_conf.sum() / n_gt),
        "precision": float(at_conf.mean()) if at_conf.size else 0.0,
        "mean_confidence_of_true_positives": float(true_conf.mean()) if true_conf.size else 0.0,
    }
