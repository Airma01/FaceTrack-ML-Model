"""Box-crop integration boundary from the existing detector to recognition."""
from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from src.inference.detect import detect_image
from src.recognition.inference import FaceRecognizer
from src.recognition.preprocessing import preprocess_array
from src.recognition.registration import IdentityRegistry


def safe_face_crops(image_bgr: np.ndarray, boxes: np.ndarray, min_face_size: int = 16):
    """Yield (box, crop) pairs after finite checks and clipping to image bounds.

    `boxes` uses the existing detector convention [x, y, width, height, score]
    in original-image coordinates. This is a rectangular box crop followed by
    resize; it is not five-point landmark alignment.
    """
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or not image_bgr.shape[0] or not image_bgr.shape[1]:
        raise ValueError("Expected a non-empty BGR image")
    if min_face_size < 1:
        raise ValueError("min_face_size must be positive")
    height, width = image_bgr.shape[:2]
    result = []
    for box in np.asarray(boxes, dtype=np.float32).reshape((-1, 5)):
        x, y, box_width, box_height, score = map(float, box)
        if not all(math.isfinite(v) for v in (x, y, box_width, box_height, score)):
            continue
        if box_width <= 0 or box_height <= 0:
            continue
        x1 = max(0, min(width, math.floor(x)))
        y1 = max(0, min(height, math.floor(y)))
        x2 = max(0, min(width, math.ceil(x + box_width)))
        y2 = max(0, min(height, math.ceil(y + box_height)))
        if x2 - x1 < min_face_size or y2 - y1 < min_face_size:
            continue
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size:
            result.append((np.asarray([x1, y1, x2 - x1, y2 - y1, score], dtype=np.float32), crop))
    return result


class DetectionRecognitionPipeline:
    """Run the trained detector, then embed safely cropped face boxes."""
    def __init__(self, detector: tf.keras.Model, recognizer: FaceRecognizer, registry: IdentityRegistry | None = None, detection_confidence: float = 0.35, nms_threshold: float = 0.45, recognition_threshold: float = 0.4, min_face_size: int = 16):
        self.detector = detector
        self.recognizer = recognizer
        self.registry = registry
        self.detection_confidence = float(detection_confidence)
        self.nms_threshold = float(nms_threshold)
        self.recognition_threshold = float(recognition_threshold)
        self.min_face_size = int(min_face_size)

    def recognize_bgr(self, image_bgr: np.ndarray) -> list[dict]:
        """Return box, detector score, cosine match result, and crop method."""
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or not image_bgr.shape[0] or not image_bgr.shape[1]:
            raise ValueError("Expected a non-empty BGR image")
        import tempfile
        # Reuse the existing detector's public path API without duplicating its
        # letterbox, decode, or NMS behavior. Temporary image is always removed.
        fd, name = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            if not cv2.imwrite(name, image_bgr):
                raise ValueError("Could not encode input frame for face detection")
            boxes = detect_image(self.detector, Path(name), self.detection_confidence, self.nms_threshold)
        finally:
            Path(name).unlink(missing_ok=True)
        crops = safe_face_crops(image_bgr, boxes, self.min_face_size)
        if not crops:
            return []
        inputs = np.stack([preprocess_array(crop, color_order="bgr") for _, crop in crops])
        embeddings = self.recognizer.embed_array(inputs)
        result = []
        for (box, _), embedding in zip(crops, embeddings):
            if self.registry is None:
                match = {"identity": None, "known": False, "similarity": None, "threshold": self.recognition_threshold}
            else:
                match = self.registry.identify_embedding(embedding)
            result.append({
                "box": box[:4].tolist(),
                "detection_score": float(box[4]),
                "identity": match.get("identity"),
                "known": bool(match.get("known", False)),
                "similarity": match.get("similarity"),
                "threshold": match.get("threshold", self.recognition_threshold),
                "crop_method": "bounding_box_resize_no_landmark_alignment",
            })
        return result

    def recognize_path(self, image_path: str | Path) -> list[dict]:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.recognize_bgr(frame)
