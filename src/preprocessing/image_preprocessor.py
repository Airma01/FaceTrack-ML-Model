"""
Image Preprocessor
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

from src.preprocessing.annotation_parser import BoundingBox, ImageAnnotation


def load_image(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    img = cv2.imread(str(path))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_with_boxes(
    image: np.ndarray,
    boxes: List[BoundingBox],
    target_size: int,
) -> Tuple[np.ndarray, List[BoundingBox]]:
    orig_h, orig_w = image.shape[:2]
    if orig_h == 0 or orig_w == 0:
        raise ValueError("Invalid image dimensions")

    scale_x = target_size / orig_w
    scale_y = target_size / orig_h

    resized = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    scaled_boxes: List[BoundingBox] = []
    for box in boxes:
        new_box = box.scale(scale_x, scale_y).clip_to_image(target_size, target_size)
        if new_box.is_valid(target_size, target_size) and new_box.area > 1.0:
            scaled_boxes.append(new_box)

    return resized, scaled_boxes


def normalize_image(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32) / 255.0


def preprocess_single(
    image_path: Path,
    annotation: ImageAnnotation,
    target_size: int,
) -> Optional[Tuple[np.ndarray, List[BoundingBox]]]:
    img = load_image(image_path)
    if img is None:
        return None

    annotation.original_height, annotation.original_width = img.shape[:2]
    resized, scaled_boxes = resize_with_boxes(img, annotation.boxes, target_size)
    normalized = normalize_image(resized)
    return normalized, scaled_boxes


def boxes_to_array(boxes: List[BoundingBox], max_faces: int) -> np.ndarray:
    if len(boxes) > max_faces:
        raise ValueError(
            f"Box array capacity ({max_faces}) is smaller than the annotation "
            f"count ({len(boxes)}); refusing to drop faces."
        )
    arr = np.zeros((max_faces, 4), dtype=np.float32)
    for i, box in enumerate(boxes):
        arr[i] = box.to_list()
    return arr