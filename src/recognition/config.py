"""Recognition defaults, isolated from the detection configuration."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RecognitionConfig:
    dataset_root: Path = Path("datasets/original/faces_webface_112x112")
    image_size: int = 112
    embedding_dim: int = 512
    margin: float = 0.5
    scale: float = 64.0
    width: float = 0.5
    blocks: tuple[int, ...] = (1, 1, 1, 1)
    batch_size: int = 64
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    validation_fraction: float = 0.1
    seed: int = 42
    early_stopping_patience: int = 6
    threshold: float = 0.4
    checkpoint_root: Path = Path("checkpoints/recognition")
    results_root: Path = Path("results/recognition")
    workers: int = 4


DEFAULT_CONFIG = RecognitionConfig()
