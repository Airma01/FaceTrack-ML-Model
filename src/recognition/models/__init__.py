"""Recognition backbone and embedding model exports."""

from src.recognition.models.embedding_model import build_embedding_model
from src.recognition.models.iresnet import IResNet, iresnet50

__all__ = ["IResNet", "iresnet50", "build_embedding_model"]
