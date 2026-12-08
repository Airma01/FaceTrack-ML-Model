"""
Face Detector – Full Model + Target Assignment + Decode + NMS
"""

from __future__ import annotations

from typing import List
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers

import config
from src.models.cnn_backbone import build_backbone
from src.models.detection_head import build_detection_head


def build_face_detector(input_shape: tuple = config.get_input_shape(), name: str = "face_detector") -> Model:
    inputs = layers.Input(shape=input_shape, name="image")
    features = build_backbone(input_shape=input_shape)(inputs)
    predictions = build_detection_head(features)
    return Model(inputs=inputs, outputs=predictions, name=name)


def encode_boxes_to_grid(
    boxes: np.ndarray,
    grid_size: int = config.GRID_SIZE,
    input_size: int = config.INPUT_SIZE,
) -> np.ndarray:
    cell_w = input_size / grid_size
    cell_h = input_size / grid_size
    target = np.zeros((grid_size, grid_size, 5), dtype=np.float32)
    area_map = np.zeros((grid_size, grid_size), dtype=np.float32)

    for box in boxes:
        x, y, w, h = box
        if w <= 0 or h <= 0:
            continue
        cx = x + w / 2.0
        cy = y + h / 2.0
        col = int(np.clip(cx / cell_w, 0, grid_size - 1))
        row = int(np.clip(cy / cell_h, 0, grid_size - 1))
        area = w * h
        if area < area_map[row, col]:
            continue
        tx = (cx / cell_w) - col
        ty = (cy / cell_h) - row
        tw = np.log(w / input_size + 1e-6)
        th = np.log(h / input_size + 1e-6)
        target[row, col] = [1.0, tx, ty, tw, th]
        area_map[row, col] = area
    return target


def batch_encode_targets(batch_boxes: np.ndarray, grid_size: int = config.GRID_SIZE, input_size: int = config.INPUT_SIZE) -> np.ndarray:
    B = batch_boxes.shape[0]
    out = np.zeros((B, grid_size, grid_size, 5), dtype=np.float32)
    for i in range(B):
        valid = batch_boxes[i, :, 2] > 0
        boxes = batch_boxes[i, valid]
        out[i] = encode_boxes_to_grid(boxes, grid_size, input_size)
    return out


def decode_predictions(
    preds: np.ndarray,
    conf_threshold: float = config.CONFIDENCE_THRESHOLD,
    input_size: int = config.INPUT_SIZE,
    grid_size: int = config.GRID_SIZE,
) -> List[np.ndarray]:
    cell_w = input_size / grid_size
    cell_h = input_size / grid_size
    results = []
    for b in range(preds.shape[0]):
        boxes = []
        for row in range(grid_size):
            for col in range(grid_size):
                conf = 1.0 / (1.0 + np.exp(-preds[b, row, col, 0]))
                if conf < conf_threshold:
                    continue
                tx, ty, tw, th = preds[b, row, col, 1:5]
                cx = (col + tx) * cell_w
                cy = (row + ty) * cell_h
                w = np.exp(tw) * input_size
                h = np.exp(th) * input_size
                x = cx - w / 2.0
                y = cy - h / 2.0
                boxes.append([x, y, w, h, conf])
        results.append(np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 5)))
    return results


def nms(boxes: np.ndarray, iou_threshold: float = config.NMS_IOU_THRESHOLD, max_detections: int = config.MAX_DETECTIONS_PER_IMAGE) -> np.ndarray:
    if boxes.shape[0] == 0:
        return boxes
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    scores = boxes[:, 4]
    order = scores.argsort()[::-1]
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


def predict_with_nms(model: Model, images: np.ndarray, conf_threshold: float = config.CONFIDENCE_THRESHOLD, iou_threshold: float = config.NMS_IOU_THRESHOLD) -> List[np.ndarray]:
    preds = model.predict(images, verbose=0)
    decoded = decode_predictions(preds, conf_threshold=conf_threshold)
    return [nms(b, iou_threshold=iou_threshold) for b in decoded]