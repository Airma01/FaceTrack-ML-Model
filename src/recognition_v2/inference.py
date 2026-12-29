"""Checkpoint-based V2 embedding and cosine verification helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from src.recognition_v2.model import build_model


def cosine_similarity(first, second) -> float:
    a, b = np.asarray(first, dtype=np.float32).reshape(-1), np.asarray(second, dtype=np.float32).reshape(-1)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Embeddings must be finite, nonempty, and have matching dimensions")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        raise ValueError("Cannot compare a zero-length embedding")
    return float(np.dot(a, b) / denom)


class FaceRecognizerV2:
    def __init__(self, checkpoint: str | Path, embedding_dim: int = 512, width: float = 0.5):
        path = str(checkpoint)
        if Path(path).suffix == ".keras":
            self.model = tf.keras.models.load_model(path)
            self.embedding_dim = self.model.embedding_dim
        elif Path(path + ".index").is_file():
            self.model = build_model(embedding_dim, width)
            tf.train.Checkpoint(model=self.model).restore(path).expect_partial()
            self.embedding_dim = embedding_dim
        else:
            raise FileNotFoundError(f"TensorFlow checkpoint or .keras model not found: {path}")

    def embed(self, image_batch) -> np.ndarray:
        x = tf.convert_to_tensor(image_batch, dtype=tf.float32)
        if x.shape.rank == 3:
            x = x[None, ...]
        tf.debugging.assert_equal(tf.shape(x)[1:], [112, 112, 3])
        return self.model(x, training=False).numpy()

    def verify(self, first, second, threshold: float = 0.4) -> dict:
        if not -1 <= threshold <= 1:
            raise ValueError("threshold must be in [-1, 1]")
        score = cosine_similarity(self.embed(first)[0], self.embed(second)[0])
        return {"similarity": score, "threshold": float(threshold), "match": score >= threshold}
