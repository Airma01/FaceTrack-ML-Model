"""Small RGB image loading and validation helpers."""
from pathlib import Path

import cv2
import numpy as np


def load_rgb(path: str | Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def validate_rgb(image) -> np.ndarray:
    result = np.asarray(image)
    if result.ndim != 3 or result.shape[2] != 3 or not result.shape[0] or not result.shape[1]:
        raise ValueError("Expected a non-empty HxWx3 RGB image")
    if not np.isfinite(result).all():
        raise ValueError("RGB image must contain finite values")
    return result
