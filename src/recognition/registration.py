"""Local JSON-backed identity registration using trained face embeddings."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from src.recognition.inference import FaceRecognizer
from src.recognition.metrics import cosine_similarity


class IdentityRegistry:
    def __init__(self, recognizer: FaceRecognizer, path: str | Path, threshold: float = 0.4):
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("similarity threshold must be within [-1, 1]")
        self.recognizer = recognizer
        self.path = Path(path)
        self.threshold = float(threshold)
        self.people: dict[str, list[list[float]]] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("checkpoint") != recognizer.checkpoint:
                raise ValueError("Registry was created with a different model checkpoint")
            self.people = data.get("identities", {})

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": 1, "checkpoint": self.recognizer.checkpoint, "embedding_dim": self.recognizer.embedding_dim, "identities": self.people}
        fd, temp_name = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, self.path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def register_embedding(self, identity: str, embedding: np.ndarray, reject_duplicates: bool = True, duplicate_threshold: float = 0.995):
        identity = str(identity).strip()
        if not identity:
            raise ValueError("identity name cannot be empty")
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.size != self.recognizer.embedding_dim or not np.isfinite(vector).all():
            raise ValueError("embedding has invalid dimensions or non-finite values")
        vector /= max(float(np.linalg.norm(vector)), 1e-12)
        if reject_duplicates:
            for known_name, references in self.people.items():
                best = max((float(cosine_similarity(vector, np.asarray(ref))) for ref in references), default=-1.0)
                if best >= duplicate_threshold:
                    if known_name == identity:
                        raise ValueError(f"This reference is already registered to {identity!r}")
                    raise ValueError(f"Reference is too similar to the existing identity {known_name!r} ({best:.4f})")
        self.people.setdefault(identity, []).append(vector.astype(float).tolist())
        self._save()

    def register_image(self, identity: str, image: str | Path):
        self.register_embedding(identity, self.recognizer.embed_path(image))

    def identify_embedding(self, embedding: np.ndarray) -> dict:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.size != self.recognizer.embedding_dim:
            raise ValueError("embedding dimension does not match the loaded model")
        scored = []
        for identity, references in self.people.items():
            scores = [float(cosine_similarity(vector, np.asarray(ref))) for ref in references]
            scored.append((max(scores), identity))
        if not scored:
            return {"identity": None, "known": False, "similarity": None, "threshold": self.threshold}
        score, identity = max(scored)
        known = score >= self.threshold
        return {"identity": identity if known else None, "candidate": identity, "known": known, "similarity": score, "threshold": self.threshold}

    def identify_image(self, image: str | Path) -> dict:
        return self.identify_embedding(self.recognizer.embed_path(image))
