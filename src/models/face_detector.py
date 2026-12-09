"""
Face Detector – Full Model
==========================
Combines the CNN backbone and the detection head.

Also contains:
  - Target assignment (ground-truth boxes → grid)
  - Decoding of network predictions back to absolute boxes
  - Non-Maximum Suppression (NMS)
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers

import config
from src.models.cnn_backbone import build_backbone
from src.models.detection_head import build_detection_head


def build_face_detector(
    input_shape: tuple = config.get_input_shape(),
    name: str = "face_detector",
) -> Model:
    """
    Build the complete detection model.

    Output tensor shape: (batch, GRID_SIZE, GRID_SIZE, 5)
        [..., 0]   = objectness logit
        [..., 1:5] = (tx, ty, tw, th)
    """
    inputs = layers.Input(shape=input_shape, name="image")
    features = build_backbone(input_shape=input_shape)(inputs)
    predictions = build_detection_head(features)
    model = Model(inputs=inputs, outputs=predictions, name=name)
    return model


def encode_boxes_to_grid(
    boxes: np.ndarray,
    grid_size: int = config.GRID_SIZE,
    input_size: int = config.INPUT_SIZE,
    return_collision_count: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, int]]:
    """
    Convert absolute boxes (N, 4) = [x, y, w, h]
    into a dense grid target of shape (grid_size, grid_size, 5).

    Assignment: cell containing face center is positive; largest face wins on collision.
    There is one prediction per cell, so each additional face assigned to an
    occupied cell is unrepresentable and is counted as a collision drop.

    Encoding:
        tx = (center_x / cell_w) - cell_col
        ty = (center_y / cell_h) - cell_row
        tw = log(w / input_size)
        th = log(h / input_size)
    """
    cell_w = input_size / grid_size
    cell_h = input_size / grid_size

    target = np.zeros((grid_size, grid_size, 5), dtype=np.float32)
    area_map = np.zeros((grid_size, grid_size), dtype=np.float32)
    collision_drops = 0

    for box in boxes:
        x, y, w, h = box
        if not np.all(np.isfinite(box)) or w <= 0 or h <= 0:
            continue
        x1 = float(np.clip(x, 0.0, input_size))
        y1 = float(np.clip(y, 0.0, input_size))
        x2 = float(np.clip(x + w, 0.0, input_size))
        y2 = float(np.clip(y + h, 0.0, input_size))
        if x2 <= x1 or y2 <= y1:
            continue
        x, y, w, h = x1, y1, x2 - x1, y2 - y1
        cx = x + w / 2.0
        cy = y + h / 2.0

        col = int(cx / cell_w)
        row = int(cy / cell_h)
        col = np.clip(col, 0, grid_size - 1)
        row = np.clip(row, 0, grid_size - 1)

        area = w * h
        if target[row, col, 0] > 0.5:
            collision_drops += 1
            if area <= area_map[row, col]:
                continue

        if area < area_map[row, col]:
            continue

        tx = (cx / cell_w) - col
        ty = (cy / cell_h) - row
        tw = np.log(w / input_size)
        th = np.log(h / input_size)

        target[row, col, 0] = 1.0
        target[row, col, 1] = tx
        target[row, col, 2] = ty
        target[row, col, 3] = tw
        target[row, col, 4] = th
        area_map[row, col] = area

    if return_collision_count:
        return target, collision_drops
    return target


def batch_encode_targets(
    batch_boxes: np.ndarray,
    grid_size: int = config.GRID_SIZE,
    input_size: int = config.INPUT_SIZE,
    return_stats: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """
    batch_boxes : (B, MAX_FACES, 4) absolute [x,y,w,h]
    returns     : (B, grid, grid, 5)
    """
    B = batch_boxes.shape[0]
    out = np.zeros((B, grid_size, grid_size, 5), dtype=np.float32)
    collision_drops = 0
    for i in range(B):
        valid = (
            np.isfinite(batch_boxes[i]).all(axis=-1)
            & (batch_boxes[i, :, 2] > 0)
            & (batch_boxes[i, :, 3] > 0)
        )
        boxes = batch_boxes[i, valid]
        out[i], dropped = encode_boxes_to_grid(
            boxes, grid_size, input_size, return_collision_count=True
        )
        collision_drops += dropped
    if return_stats:
        positive_cells = int(np.count_nonzero(out[..., 0] > 0.5))
        return out, {
            "positive_grid_cells": positive_cells,
            "negative_grid_cells": int(B * grid_size * grid_size - positive_cells),
            "face_annotations_dropped_due_to_grid_collisions": collision_drops,
        }
    return out


def decode_predictions(
    preds: np.ndarray,
    conf_threshold: float = config.CONFIDENCE_THRESHOLD,
    input_size: int = config.INPUT_SIZE,
    grid_size: int = config.GRID_SIZE,
) -> List[np.ndarray]:
    """
    Decode network output into absolute boxes.

    Objectness channel is a **logit** (raw output). Sigmoid is applied here.
    Box channels: (tx, ty, tw, th)
        cx = (col + tx) * cell_w
        cy = (row + ty) * cell_h
        w  = exp(tw) * input_size
        h  = exp(th) * input_size

    returns: list of (N_i, 5) arrays [x, y, w, h, confidence]
             Boxes are clipped to the image bounds.
    """
    cell_w = input_size / grid_size
    cell_h = input_size / grid_size
    results = []

    B = preds.shape[0]
    for b in range(B):
        boxes = []
        for row in range(grid_size):
            for col in range(grid_size):
                obj_logit = float(preds[b, row, col, 0])
                conf = 1.0 / (1.0 + np.exp(-np.clip(obj_logit, -50.0, 50.0)))
                if conf < conf_threshold:
                    continue
                tx, ty, tw, th = [float(v) for v in preds[b, row, col, 1:5]]
                # Bound exponentiation for numeric safety without clipping valid
                # training targets (which can encode faces smaller than 2 px).
                tw = float(np.clip(tw, -20.0, 20.0))
                th = float(np.clip(th, -20.0, 20.0))
                cx = (col + tx) * cell_w
                cy = (row + ty) * cell_h
                w = float(np.exp(tw) * input_size)
                h = float(np.exp(th) * input_size)
                x = cx - w / 2.0
                y = cy - h / 2.0
                # Clip box to image
                x2 = min(float(input_size), max(0.0, x + w))
                y2 = min(float(input_size), max(0.0, y + h))
                x1 = min(max(0.0, x), float(input_size))
                y1 = min(max(0.0, y), float(input_size))
                w_c = max(0.0, x2 - x1)
                h_c = max(0.0, y2 - y1)
                if w_c <= 0.0 or h_c <= 0.0:
                    continue
                boxes.append([x1, y1, w_c, h_c, conf])
        results.append(
            np.array(boxes, dtype=np.float32) if boxes
            else np.zeros((0, 5), dtype=np.float32)
        )
    return results


def nms(
    boxes: np.ndarray,
    iou_threshold: float = config.NMS_IOU_THRESHOLD,
    max_detections: int = config.MAX_DETECTIONS_PER_IMAGE,
) -> np.ndarray:
    """Classic greedy NMS. boxes: (N, 5) [x, y, w, h, score]"""
    if boxes.shape[0] == 0:
        return boxes

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    scores = boxes[:, 4]

    if max_detections <= 0:
        return boxes[:0]
    if not np.isfinite(boxes).all():
        raise ValueError("NMS input boxes and scores must be finite.")

    order = np.argsort(-scores, kind="stable")
    keep = []

    while order.size > 0 and len(keep) < max_detections:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = (x2[i] - x1[i]) * (y2[i] - y1[i])
        area_rest = (x2[order[1:]] - x1[order[1:]]) * (y2[order[1:]] - y1[order[1:]])
        iou = inter / (area_i + area_rest - inter + 1e-6)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return boxes[keep]


def predict_with_nms(
    model: Model,
    images: np.ndarray,
    conf_threshold: float = config.CONFIDENCE_THRESHOLD,
    iou_threshold: float = config.NMS_IOU_THRESHOLD,
) -> List[np.ndarray]:
    preds = model.predict(images, verbose=0)
    decoded = decode_predictions(preds, conf_threshold=conf_threshold)
    return [nms(b, iou_threshold=iou_threshold) for b in decoded]


if __name__ == "__main__":
    model = build_face_detector()
    model.summary()
    dummy = tf.zeros((2, config.INPUT_SIZE, config.INPUT_SIZE, 3))
    out = model(dummy)
    print("Model output shape:", out.shape)
    assert out.shape == (2, config.GRID_SIZE, config.GRID_SIZE, 5)
    print("Model construction test passed.")