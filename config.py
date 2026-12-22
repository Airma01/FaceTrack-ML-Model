"""
FaceTrack-ML-Model Configuration
================================
"""

from pathlib import Path
from typing import Tuple, Optional, Dict

PROJECT_ROOT = Path(__file__).resolve().parent

WIDER_FACE_ROOT = PROJECT_ROOT / "datasets" / "original" / "WIDER_FACE"
WIDER_TRAIN_IMAGES = WIDER_FACE_ROOT / "WIDER_train" / "images"
WIDER_VAL_IMAGES = WIDER_FACE_ROOT / "WIDER_val" / "images"
WIDER_TRAIN_ANNOT = WIDER_FACE_ROOT / "wider_face_split" / "wider_face_train_bbx_gt.txt"
WIDER_VAL_ANNOT = WIDER_FACE_ROOT / "wider_face_split" / "wider_face_val_bbx_gt.txt"

PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
PROCESSED_TRAIN_JSON = PROCESSED_DIR / "train_annotations.json"
PROCESSED_VAL_JSON = PROCESSED_DIR / "val_annotations.json"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CORRECTED_CHECKPOINT_DIR = CHECKPOINT_DIR / "corrected"
BEST_MODEL_DIR = CORRECTED_CHECKPOINT_DIR / "best_model"
LATEST_MODEL_DIR = CORRECTED_CHECKPOINT_DIR / "latest_model"
LEGACY_BEST_MODEL_DIR = CHECKPOINT_DIR / "best_model"
LEGACY_LATEST_MODEL_DIR = CHECKPOINT_DIR / "latest_model"
RESULTS_DIR = PROJECT_ROOT / "results"
TRAINING_HISTORY_DIR = RESULTS_DIR / "training_history"
EVALUATION_DIR = RESULTS_DIR / "evaluation"
SAMPLE_PREDICTIONS_DIR = EVALUATION_DIR / "sample_predictions"
CORRECTED_EVALUATION_DIR = EVALUATION_DIR / "corrected"
CORRECTED_SAMPLE_PREDICTIONS_DIR = CORRECTED_EVALUATION_DIR / "sample_predictions"

INPUT_SIZE: int = 320
GRID_SIZE: int = 10
NUM_GRID_CELLS: int = GRID_SIZE * GRID_SIZE
# Minimum annotation padding only; it is not an annotation truncation limit.
MAX_FACES_PER_IMAGE: int = 20

BATCH_SIZE: int = 8
NUM_EPOCHS: int = 50
LEARNING_RATE: float = 1e-3
NUM_WORKERS: int = 2

TRAIN_SUBSET_SIZE: Optional[int] = 2000
VAL_SUBSET_SIZE: Optional[int] = 2000

EARLY_STOPPING_PATIENCE: int = 15          # increased from 5 so it doesn't stop so fast
REDUCE_LR_PATIENCE: int = 3
REDUCE_LR_FACTOR: float = 0.5
MIN_LEARNING_RATE: float = 1e-6

CONFIDENCE_THRESHOLD: float = 0.3
NMS_IOU_THRESHOLD: float = 0.45
MAX_DETECTIONS_PER_IMAGE: int = 50

IOU_EVALUATION_THRESHOLD: float = 0.5
IOU_THRESHOLDS_AP: tuple = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)

AUG_HORIZONTAL_FLIP_PROB: float = 0.5
AUG_BRIGHTNESS_MAX_DELTA: float = 0.2
AUG_CONTRAST_LOWER: float = 0.8
AUG_CONTRAST_UPPER: float = 1.2

SEED: int = 42


def get_input_shape() -> Tuple[int, int, int]:
    return (INPUT_SIZE, INPUT_SIZE, 3)


def ensure_dirs() -> None:
    for d in (
        CHECKPOINT_DIR,
        CORRECTED_CHECKPOINT_DIR,
        BEST_MODEL_DIR,
        LATEST_MODEL_DIR,
        RESULTS_DIR,
        TRAINING_HISTORY_DIR,
        EVALUATION_DIR,
        SAMPLE_PREDICTIONS_DIR,
        CORRECTED_EVALUATION_DIR,
        CORRECTED_SAMPLE_PREDICTIONS_DIR,
        PROCESSED_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# AFLW2000-3D and combined WIDER FACE + AFLW2000 training.
# Nothing above this line changed; WIDER-only runs use the same paths as before.
# ---------------------------------------------------------------------------
DATASET_ROOT = PROJECT_ROOT / "datasets"
AFLW_ROOT = DATASET_ROOT / "original" / "AFLW2000"

COMBINED_DATASET_ROOT = PROCESSED_DIR / "combined"
COMBINED_TRAIN_JSON = COMBINED_DATASET_ROOT / "train_annotations.json"
COMBINED_VAL_WIDER_JSON = COMBINED_DATASET_ROOT / "val_wider_annotations.json"
COMBINED_VAL_AFLW_JSON = COMBINED_DATASET_ROOT / "val_aflw_annotations.json"
COMBINED_STATS_JSON = COMBINED_DATASET_ROOT / "preparation_stats.json"

# AFLW2000-only experiment (kept apart from the combined files).
AFLW_DATASET_ROOT = PROCESSED_DIR / "aflw2000"
AFLW_TRAIN_JSON = AFLW_DATASET_ROOT / "train_annotations.json"
AFLW_VAL_JSON = AFLW_DATASET_ROOT / "val_annotations.json"
AFLW_STATS_JSON = AFLW_DATASET_ROOT / "preparation_stats.json"

# Image paths stored in JSON are relative to the root of their "source".
SOURCE_TRAIN_ROOTS: Dict[str, Path] = {"WIDER_FACE": WIDER_TRAIN_IMAGES, "AFLW2000": AFLW_ROOT}
SOURCE_VAL_ROOTS: Dict[str, Path] = {"WIDER_FACE": WIDER_VAL_IMAGES, "AFLW2000": AFLW_ROOT}

COMBINED_CHECKPOINT_DIR = CHECKPOINT_DIR / "wider_aflw_combined"
AFLW_CHECKPOINT_DIR = CHECKPOINT_DIR / "aflw2000_only"
COMBINED_EVALUATION_DIR = EVALUATION_DIR / "combined"

AFLW_VAL_FRACTION: float = 0.2  # 2000 files -> 1600 train / 400 val

# WIDER subset sizes for combined preparation. Train follows the WIDER-only
# baseline (2000) so that adding AFLW2000 is the only change in the experiment.
# None = every WIDER image.
COMBINED_WIDER_TRAIN_SUBSET: Optional[int] = TRAIN_SUBSET_SIZE
COMBINED_WIDER_VAL_SUBSET: Optional[int] = None

# Fractions of the landmark box added on each side (left, top, right, bottom).
# 68-point landmarks stop at the eyebrows; WIDER boxes include the forehead.
# The top margin is a heuristic, not ground truth. Verify it visually.
AFLW_BOX_MARGINS: Tuple[float, float, float, float] = (0.0, 0.2, 0.0, 0.0)

# "natural" | "balanced" | "weighted"
SAMPLING_STRATEGY: str = "natural"
AFLW_SAMPLING_WEIGHT: float = 0.3  # AFLW share of each epoch for "weighted"

# Best combined model: lowest w * val_wider_loss + (1 - w) * val_aflw_loss
CHECKPOINT_WIDER_WEIGHT: float = 0.5
