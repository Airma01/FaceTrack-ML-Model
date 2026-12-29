"""Existing detector-to-recognizer adapter exposed at the integration layer."""

from src.recognition.detection_adapter import DetectionRecognitionPipeline, safe_face_crops
from src.preprocessing.face_alignment import align_face
from src.recognition.preprocessing import preprocess_array
import numpy as np


class RetinaFaceRecognitionPipeline:
    """Use RetinaFace landmarks, five-point alignment, and the embedder."""

    def __init__(self, detector, recognizer, registry=None, recognition_threshold: float = 0.4):
        if not -1.0 <= recognition_threshold <= 1.0:
            raise ValueError("recognition_threshold must be in [-1, 1]")
        self.detector = detector
        self.recognizer = recognizer
        self.registry = registry
        self.recognition_threshold = float(recognition_threshold)

    def recognize_rgb(self, image_rgb: np.ndarray) -> list[dict]:
        faces = self.detector.detect(image_rgb)
        aligned_pairs = []
        for face in faces:
            try:
                aligned = align_face(image_rgb, face.landmarks, output_size=112)
            except (TypeError, ValueError):
                continue
            aligned_pairs.append((face, aligned))
        if not aligned_pairs:
            return []
        inputs = np.stack([preprocess_array(aligned, "rgb") for _, aligned in aligned_pairs])
        embeddings = self.recognizer.embed_array(inputs)
        results = []
        for (face, _), embedding in zip(aligned_pairs, embeddings):
            if self.registry is None:
                match = {"identity": None, "known": False, "similarity": None, "threshold": self.recognition_threshold}
            else:
                match = self.registry.identify_embedding(embedding)
            results.append({
                "box": np.asarray(face.box, dtype=np.float32).tolist(),
                "landmarks": np.asarray(face.landmarks, dtype=np.float32).tolist(),
                "detection_score": float(face.confidence),
                "identity": match.get("identity"),
                "known": bool(match.get("known", False)),
                "similarity": match.get("similarity"),
                "threshold": match.get("threshold", self.recognition_threshold),
                "alignment": "five_point_similarity_112",
            })
        return results

    def recognize_bgr(self, image_bgr: np.ndarray) -> list[dict]:
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected a non-empty HxWx3 BGR image")
        return self.recognize_rgb(np.ascontiguousarray(image_bgr[..., ::-1]))

    def recognize_path(self, image_path):
        import cv2
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.recognize_bgr(image_bgr)

__all__ = ["DetectionRecognitionPipeline", "RetinaFaceRecognitionPipeline", "safe_face_crops"]
