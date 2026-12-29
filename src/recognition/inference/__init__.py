"""Recognition inference and face database exports."""

from src.recognition.inference.embedding import FaceRecognizer
from src.recognition.inference.face_database import IdentityRegistry

__all__ = ["FaceRecognizer", "IdentityRegistry"]
