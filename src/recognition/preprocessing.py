"""Shared face-image preprocessing for training, evaluation, and inference."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from src.recognition.dataset import preprocess_image


def preprocess_path(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Face image does not exist: {path}")
    try:
        with Image.open(path) as image:
            return preprocess_image(image, training=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not decode face image {path}: {exc}") from exc


def preprocess_bytes(encoded: bytes) -> np.ndarray:
    try:
        import io
        with Image.open(io.BytesIO(encoded)) as image:
            return preprocess_image(image, training=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not decode encoded face image: {exc}") from exc


def preprocess_array(image: np.ndarray, color_order: str = "rgb") -> np.ndarray:
    """Preprocess a uint8 RGB/BGR crop using the same path as evaluation.

    The detector returns crops from OpenCV BGR frames. This helper makes the
    conversion explicit and does not claim landmark-based face alignment.
    """
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or array.shape[0] <= 0 or array.shape[1] <= 0:
        raise ValueError(f"Expected a non-empty three-channel crop, got {array.shape}")
    if color_order.lower() == "bgr":
        array = array[..., ::-1]
    elif color_order.lower() != "rgb":
        raise ValueError("color_order must be 'rgb' or 'bgr'")
    if array.dtype != np.uint8:
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError("Face crop must contain finite numeric pixel values")
        array = np.clip(array, 0, 255).astype(np.uint8)
    return preprocess_image(Image.fromarray(np.ascontiguousarray(array)), training=False)
