"""Recognition defaults, isolated from the detection configuration."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RecognitionConfig:
    dataset_root: Path = Path("datasets/original/faces_webface_112x112")
    image_size: int = 112
    input_channels: int = 3
    embedding_dim: int = 512
    backbone: str = "IResNet50"
    iresnet_stage_depths: tuple[int, ...] = (3, 4, 14, 3)
    iresnet_stage_channels: tuple[int, ...] = (64, 128, 256, 512)
    retinaface_backend: str = "pytorch"
    retinaface_weights: Path = Path("checkpoints/retinaface/Resnet50_Final.pth")
    preprocessing_cache_root: Path = Path("datasets/processed/recognition/aligned")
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

    @property
    def arcface_scale(self) -> float:
        return self.scale

    @property
    def arcface_margin(self) -> float:
        return self.margin


DEFAULT_CONFIG = RecognitionConfig()
