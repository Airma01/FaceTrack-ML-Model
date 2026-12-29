"""Shared aligned-face preprocessing for recognition inference and caching."""
from __future__ import annotations

import numpy as np

from src.preprocessing.face_alignment import align_face
from src.recognition.preprocessing import preprocess_array


def preprocess_detected_face(image_rgb: np.ndarray, landmarks) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(aligned_rgb_uint8, normalized_float32)`` for one face."""
    aligned = align_face(image_rgb, landmarks, output_size=112)
    return aligned, preprocess_array(aligned, color_order="rgb")
