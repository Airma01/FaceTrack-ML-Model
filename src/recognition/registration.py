"""Local JSON-backed identity registration using trained face embeddings."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import tempfile
import math

import numpy as np

from src.recognition.inference import FaceRecognizer
from src.recognition.metrics import cosine_similarity


class IdentityRegistry:
    def __init__(self, recognizer: FaceRecognizer, path: str | Path, threshold: float = 0.4):
        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError("similarity threshold must be within [-1, 1]")
        self.recognizer = recognizer
        self.path = Path(path)
        self.threshold = float(threshold)
        self._model_fingerprint = self._fingerprint(recognizer.checkpoint)
        self._people: dict[str, list[list[float]]] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("checkpoint") != recognizer.checkpoint or data.get("model_fingerprint") != self._model_fingerprint:
                raise ValueError("Registry was created with a different model checkpoint")
            identities = data.get("identities", {})
            if not isinstance(identities, dict):
                raise ValueError("Registry identities field must be a JSON object")
            for identity, references in identities.items():
                self._validate_identity(identity)
                if not isinstance(references, list) or not references:
                    raise ValueError(f"Registry identity {identity!r} has no reference embeddings")
                normalized = []
                for reference in references:
                    vector = self._validated_vector(reference)
                    normalized.append(vector.astype(float).tolist())
                self._people[identity] = normalized

    @staticmethod
    def _fingerprint(checkpoint: str | Path) -> str:
        prefix = Path(checkpoint)
        if prefix.suffix.lower() == ".keras":
            paths = [prefix] if prefix.is_file() else []
        else:
            paths = sorted(prefix.parent.glob(prefix.name + ".*"))
            paths = [p for p in paths if p.name.endswith(".index") or ".data-" in p.name]
        if not paths:
            raise FileNotFoundError(f"Checkpoint files are missing for registry fingerprint: {prefix}")
        digest = hashlib.sha256()
        for file_path in paths:
            digest.update(file_path.name.encode("utf-8"))
            with file_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _validate_identity(identity):
        if not isinstance(identity, str):
            raise ValueError("identity name must be text")
        if not identity.strip() or len(identity) > 128 or any(ord(char) < 32 or ord(char) == 127 for char in identity):
            raise ValueError("identity name must be 1–128 printable characters")

    def _validated_vector(self, embedding) -> np.ndarray:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.size != self.recognizer.embedding_dim or not np.isfinite(vector).all():
            raise ValueError("embedding has invalid dimensions or non-finite values")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError("embedding must have a nonzero finite norm")
        return vector / norm

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": 2, "checkpoint": self.recognizer.checkpoint, "model_fingerprint": self._model_fingerprint, "embedding_dim": self.recognizer.embedding_dim, "identities": self._people}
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
        identity = identity.strip() if isinstance(identity, str) else identity
        self._validate_identity(identity)
        if not math.isfinite(duplicate_threshold) or not -1.0 <= duplicate_threshold <= 1.0:
            raise ValueError("duplicate threshold must be finite and within [-1, 1]")
        vector = self._validated_vector(embedding)
        if reject_duplicates:
            for known_name, references in self._people.items():
                best = max((float(cosine_similarity(vector, np.asarray(ref))) for ref in references), default=-1.0)
                if best >= duplicate_threshold:
                    if known_name == identity:
                        raise ValueError(f"This reference is already registered to {identity!r}")
                    raise ValueError(f"Reference is too similar to the existing identity {known_name!r} ({best:.4f})")
        self._people.setdefault(identity, []).append(vector.astype(float).tolist())
        self._save()

    def register_image(self, identity: str, image: str | Path):
        self.register_embedding(identity, self.recognizer.embed_path(image))

    def identify_embedding(self, embedding: np.ndarray) -> dict:
        vector = self._validated_vector(embedding)
        scored = []
        for identity, references in self._people.items():
            scores = [float(cosine_similarity(vector, np.asarray(ref))) for ref in references]
            scored.append((max(scores), identity))
        if not scored:
            return {"identity": None, "known": False, "similarity": None, "threshold": self.threshold}
        score, identity = max(scored)
        known = score >= self.threshold
        return {"identity": identity if known else None, "candidate": identity, "known": known, "similarity": score, "threshold": self.threshold}

    def identify_image(self, image: str | Path) -> dict:
        return self.identify_embedding(self.recognizer.embed_path(image))
