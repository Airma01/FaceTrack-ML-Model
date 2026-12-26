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
