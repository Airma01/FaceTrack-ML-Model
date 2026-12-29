"""Build the recognition-only embedding model without an ArcFace head."""
from src.recognition.models.iresnet import IResNet, iresnet50


def build_embedding_model(embedding_dim: int = 512, input_size: int = 112) -> IResNet:
    """Return a randomly initialized IResNet50 with normalized embeddings."""
    return iresnet50(embedding_dim, (input_size, input_size, 3))


__all__ = ["IResNet", "build_embedding_model"]
