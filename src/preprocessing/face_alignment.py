"""Five-point similarity alignment to the 112x112 ArcFace reference face."""
from __future__ import annotations

import cv2
import numpy as np


ARCFACE_112_TEMPLATE = np.asarray(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float32,
)


def estimate_similarity_transform(landmarks, reference=ARCFACE_112_TEMPLATE) -> np.ndarray:
    """Estimate a non-reflecting 2D similarity transform from five point pairs."""
    source = np.asarray(landmarks, dtype=np.float64)
    target = np.asarray(reference, dtype=np.float64)
    if source.shape != (5, 2) or target.shape != (5, 2):
        raise ValueError("landmarks and reference must each have shape (5, 2)")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("landmarks must contain only finite coordinates")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    variance = float(np.sum(source_centered * source_centered) / len(source))
    if variance <= 1e-12:
        raise ValueError("landmarks are degenerate and cannot define a similarity transform")
    covariance = target_centered.T @ source_centered / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(2)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    scale = float(np.sum(singular * np.diag(correction)) / variance)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("landmarks do not define a valid positive-scale transform")
    translation = target_mean - scale * (rotation @ source_mean)
    return np.concatenate((scale * rotation, translation[:, None]), axis=1).astype(np.float32)


def align_face(image_rgb, landmarks, output_size: int = 112) -> np.ndarray:
    """Warp an RGB image so ordered eye/nose/mouth points match the template."""
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError("image_rgb must be a non-empty HxWx3 RGB image")
    if output_size != 112:
        raise ValueError("the configured ArcFace landmark template is defined for 112x112 output")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("image_rgb must contain finite numeric pixel values")
    transform = estimate_similarity_transform(landmarks)
    return cv2.warpAffine(
        np.ascontiguousarray(np.clip(image, 0, 255).astype(np.uint8)),
        transform,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def align_faces(image_rgb, detections, output_size: int = 112) -> list[np.ndarray]:
    """Align each detection's five landmarks, skipping invalid detections."""
    aligned = []
    for detection in detections:
        try:
            landmarks = detection.landmarks if hasattr(detection, "landmarks") else detection["landmarks"]
            aligned.append(align_face(image_rgb, landmarks, output_size))
        except (KeyError, TypeError, ValueError):
            continue
    return aligned
