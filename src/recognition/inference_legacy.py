"""Checkpoint loading and two-image face verification command line interface."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.recognition.metrics import cosine_similarity
from src.recognition.model import build_model
from src.recognition.preprocessing import preprocess_path


def resolve_checkpoint(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".keras":
        if path.is_file():
            return str(path)
        raise FileNotFoundError(f"Keras embedding model not found: {path}")
    if path.is_dir():
        for name in ("best_model.keras", "latest_model.keras"):
            model_path = path / name
            if model_path.is_file():
                return str(model_path)
        checkpoint = tf.train.latest_checkpoint(str(path))
        if checkpoint:
            return checkpoint
        raise FileNotFoundError(f"No TensorFlow checkpoint found under {path}")
    if str(path).endswith(".index"):
        path = Path(str(path)[:-6])
    if not Path(str(path) + ".index").is_file():
        raise FileNotFoundError(f"Recognition checkpoint not found: {path} (expected {path}.index)")
    return str(path)


class FaceRecognizer:
    def __init__(self, checkpoint: str | Path, embedding_dim: int = 512, width: float = 0.5, device: str = "/CPU:0", blocks=(1, 1, 1, 1), backbone: str | None = None):
        self.checkpoint = resolve_checkpoint(checkpoint)
        self.device = device
        if self.checkpoint.lower().endswith(".keras"):
            with tf.device(device):
                self.model = tf.keras.models.load_model(self.checkpoint)
            self.embedding_dim = int(getattr(self.model, "embedding_dim", embedding_dim))
        else:
            backbone = backbone or self._checkpoint_backbone(self.checkpoint)
            if backbone == "iresnet50":
                from src.recognition.models.embedding_model import build_embedding_model
                self.model = build_embedding_model(embedding_dim, input_size=112)
            elif backbone == "legacy":
                self.model = build_model(embedding_dim=embedding_dim, width=width, blocks=blocks)
            else:
                raise ValueError(f"Unsupported recognition backbone: {backbone}")
            with tf.device(device):
                tf.train.Checkpoint(model=self.model).restore(self.checkpoint).expect_partial()
            self.embedding_dim = int(getattr(self.model, "embedding_dim", embedding_dim))

    @staticmethod
    def _checkpoint_backbone(checkpoint: str) -> str:
        """Read the training run metadata; old checkpoints default to legacy."""
        run_config = Path(checkpoint).parent.parent / "run_config.json"
        if not run_config.is_file():
            return "legacy"
        try:
            payload = json.loads(run_config.read_text(encoding="utf-8"))
            return str(payload.get("args", {}).get("backbone", "legacy"))
        except (OSError, ValueError, TypeError):
            return "legacy"

    def embed_array(self, batch: np.ndarray) -> np.ndarray:
        x = np.asarray(batch, dtype=np.float32)
        if x.ndim == 3:
            x = x[None, ...]
        if x.ndim != 4 or x.shape[1:] != (112, 112, 3):
            raise ValueError(f"Expected image tensor [N,112,112,3], got {x.shape}")
        with tf.device(self.device):
            embeddings = self.model(x, training=False).numpy()
        return embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)

    def embed_path(self, path: str | Path) -> np.ndarray:
        return self.embed_array(preprocess_path(path))[0]

    def compare(self, image1: str | Path, image2: str | Path, threshold: float = 0.4) -> dict:
        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError("similarity threshold must be finite and within [-1, 1]")
        first, second = self.embed_path(image1), self.embed_path(image2)
        score = float(cosine_similarity(first, second))
        return {"similarity": score, "threshold": float(threshold), "match": score >= threshold, "checkpoint": self.checkpoint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image1", required=True, type=Path)
    parser.add_argument("--image2", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--width", type=float, default=0.5)
    parser.add_argument("--blocks", type=int, nargs=4, default=(1, 1, 1, 1), metavar=("S1", "S2", "S3", "S4"))
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="auto")
    args = parser.parse_args()
    gpus = tf.config.list_physical_devices("GPU")
    if args.device == "gpu" and not gpus:
        raise RuntimeError("GPU requested but TensorFlow reports no CUDA GPU")
    device = "/GPU:0" if args.device == "gpu" or (args.device == "auto" and gpus) else "/CPU:0"
    recognizer = FaceRecognizer(args.checkpoint, args.embedding_dim, args.width, device, tuple(args.blocks))
    result = recognizer.compare(args.image1, args.image2, args.threshold)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
