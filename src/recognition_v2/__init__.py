"""CelebA identity based Recognition V2 components."""

from src.recognition_v2.arcface import ArcFaceHead
from src.recognition_v2.model import build_model

__all__ = ["ArcFaceHead", "build_model"]
