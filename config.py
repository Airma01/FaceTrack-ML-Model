"""
FaceTrack-ML-Model Configuration
================================
Central place for all important settings.
"""

from pathlib import Path
from typing import Tuple

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

WIDER_FACE_ROOT = PROJECT_ROOT / "datasets" / "original" / "WIDER_FACE"
WIDER_TRAIN_IMAGES = WIDER_FACE_ROOT / "WIDER_train" / "images"
WIDER_VAL_IMAGES = WIDER_FACE_ROOT / "WIDER_val" / "images"
WIDER_TRAIN_ANNOT = WIDER_FACE_ROOT / "wider_face_split" / "wider_face_train_bbx_gt.txt"
WIDER_VAL_ANNOT = WIDER_FACE_ROOT / "wider_face_split" / "wider_face_val_bbx_gt.txt"

PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
PROCESSED_TRAIN_JSON = PROCESSED_DIR / "train_annotations.json"
PROCESSED_VAL_JSON = PROCESSED_DIR / "val_annotations.json"

# ---------------------------------------------------------------------------
# Image & model geometry (limited hardware)
# ---------------------------------------------------------------------------
INPUT_SIZE: int = 320
GRID_SIZE: int = 10
NUM_GRID_CELLS: int = GRID_SIZE * GRID_SIZE
MAX_FACES_PER_IMAGE: int = 20

# ---------------------------------------------------------------------------
# Training hyper-parameters (small-scale)
# ---------------------------------------------------------------------------
BATCH_SIZE: int = 4
NUM_EPOCHS: int = 5
LEARNING_RATE: float = 1e-3
NUM_WORKERS: int = 2

TRAIN_SUBSET_SIZE: int | None = 200
VAL_SUBSET_SIZE: int | None = 50

# ---------------------------------------------------------------------------
# Detection thresholds
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD: float = 0.3
NMS_IOU_THRESHOLD: float = 0.45
MAX_DETECTIONS_PER_IMAGE: int = 50

# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
AUG_HORIZONTAL_FLIP_PROB: float = 0.5
AUG_BRIGHTNESS_MAX_DELTA: float = 0.2
AUG_CONTRAST_LOWER: float = 0.8
AUG_CONTRAST_UPPER: float = 1.2

SEED: int = 42


def get_input_shape() -> Tuple[int, int, int]:
    return (INPUT_SIZE, INPUT_SIZE, 3)