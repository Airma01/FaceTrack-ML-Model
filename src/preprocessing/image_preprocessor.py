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


def resize_image(image: np.ndarray, target_size: int) -> np.ndarray:
    if target_size <= 0:
        raise ValueError("target_size must be positive")
    if image.ndim < 2 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Invalid image dimensions")
    return cv2.resize(
        image, (target_size, target_size), interpolation=cv2.INTER_LINEAR
    )


def letterbox_image(
    image: np.ndarray,
    target_size: int,
    color: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, dict]:
    """Resize an RGB image without changing aspect ratio and center-pad it.

    The returned metadata matches `src.inference.detect.map_boxes_to_original`.
    This is an additive helper for detection inference; detection training and
    its model are unchanged.
    """
    if target_size <= 0:
        raise ValueError("target_size must be positive")
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image must have non-empty HxWx3 shape")
    orig_h, orig_w = image.shape[:2]
    scale = min(target_size / orig_w, target_size / orig_h)
    resized_w = max(1, min(target_size, int(round(orig_w * scale))))
    resized_h = max(1, min(target_size, int(round(orig_h * scale))))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_left = (target_size - resized_w) // 2
    pad_top = (target_size - resized_h) // 2
    canvas = np.empty((target_size, target_size, 3), dtype=image.dtype)
    canvas[...] = color
    canvas[pad_top:pad_top + resized_h, pad_left:pad_left + resized_w] = resized
    meta = {
        "scale": scale,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "letterbox": True,
    }
    return canvas, meta


def scale_boxes(
    boxes: List[BoundingBox],
    scale_x: float,
    scale_y: float,
    target_width: int,
    target_height: int,
) -> List[BoundingBox]:
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError("Box scale factors must be positive")
    if target_width <= 0 or target_height <= 0:
        raise ValueError("Target image dimensions must be positive")

    scaled_boxes: List[BoundingBox] = []
    for box in boxes:
        if not box.is_valid():
            continue
        scaled = box.scale(scale_x, scale_y).clip_to_image(
            target_width, target_height
        )
        if scaled.is_valid(target_width, target_height):
            scaled_boxes.append(scaled)
    return scaled_boxes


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

    resized = resize_image(image, target_size)
    scaled_boxes = scale_boxes(
        boxes, scale_x, scale_y, target_size, target_size
    )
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
