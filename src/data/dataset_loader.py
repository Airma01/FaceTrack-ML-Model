"""
Stage 2 – TensorFlow Dataset Loader
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
from collections import Counter

import numpy as np
import tensorflow as tf

import config
from src.data.data_augmentation import apply_augmentation
from src.preprocessing.image_preprocessor import (
    load_image,
    normalize_image,
    resize_image,
    scale_boxes,
)
from src.preprocessing.annotation_parser import BoundingBox

logger = logging.getLogger(__name__)


def _load_json(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_targets(boxes: List[List[float]], max_faces: int) -> np.ndarray:
    if len(boxes) > max_faces:
        raise ValueError(
            f"Target padding capacity ({max_faces}) is smaller than the "
            f"annotation count ({len(boxes)}); refusing to drop faces."
        )
    targets = np.zeros((max_faces, 5), dtype=np.float32)
    for i, box in enumerate(boxes):
        x, y, w, h = box
        if (
            not np.isfinite(box).all()
            or w <= 0
            or h <= 0
            or x < 0
            or y < 0
            or x + w > config.INPUT_SIZE
            or y + h > config.INPUT_SIZE
        ):
            raise ValueError(f"Invalid or out-of-bounds target box: {box}")
        targets[i, 0] = 1.0
        targets[i, 1:5] = [x, y, w, h]
    return targets


class FaceDetectionDataset:
    def __init__(
        self,
        json_path: Path,
        images_root: Path,
        training: bool = False,
        subset_size: Optional[int] = None,
        source_roots: Optional[Dict[str, Path]] = None,
        subset_per_source: Optional[int] = None,
        sampling: str = "natural",
        aflw_weight: float = config.AFLW_SAMPLING_WEIGHT,
    ):
        self.json_path = json_path
        self.images_root = images_root
        self.training = training
        self.source_roots = source_roots
        if sampling not in ("natural", "balanced", "weighted"):
            raise ValueError(f"Unknown sampling strategy: {sampling}")
        self.sampling = sampling
        self.aflw_weight = aflw_weight
        self.epoch = 0  # set by the training loop for reproducible ordering

        if not json_path.is_file():
            raise FileNotFoundError(
                f"Processed annotation file not found: {json_path}\n"
                "Run Stage 1 first:  python -m src.preprocessing.prepare_dataset"
            )

        self.samples = _load_json(json_path)
        if subset_size is not None and subset_size < len(self.samples):
            self.samples = self.samples[:subset_size]
        if subset_per_source is not None:
            seen: Counter = Counter()
            kept = []
            for sample in self.samples:
                source = sample.get("source", "WIDER_FACE")
                if seen[source] < subset_per_source:
                    kept.append(sample)
                    seen[source] += 1
            self.samples = kept
        self.max_faces_per_image = max(
            config.MAX_FACES_PER_IMAGE,
            max((len(sample.get("boxes", [])) for sample in self.samples), default=0),
        )
        self.images_over_configured_face_capacity = sum(
            len(sample.get("boxes", [])) > config.MAX_FACES_PER_IMAGE
            for sample in self.samples
        )
        self.annotations_over_configured_face_capacity = sum(
            max(0, len(sample.get("boxes", [])) - config.MAX_FACES_PER_IMAGE)
            for sample in self.samples
        )

        logger.info(
            "Loaded %d samples from %s (training=%s; max faces=%d; "
            "%d images exceed configured padding capacity, all retained)",
            len(self.samples), json_path.name, training, self.max_faces_per_image,
            self.images_over_configured_face_capacity,
        )

        if source_roots is not None:
            logger.info("Samples per source: %s", self.source_counts())

    def __len__(self) -> int:
        return len(self.samples)

    def source_counts(self) -> Dict[str, int]:
        return dict(Counter(s.get("source", "WIDER_FACE") for s in self.samples))

    def epoch_indices(self, epoch: int) -> np.ndarray:
        """
        Fully shuffled sample order for one epoch (same length as the dataset).

        "balanced" gives each source an equal share and "weighted" gives AFLW2000
        aflw_weight of the epoch. A source that needs more draws than it has is
        cycled through whole permutations before any image repeats.
        """
        rng = np.random.default_rng([config.SEED, epoch])
        total = len(self.samples)
        groups: Dict[str, List[int]] = {}
        for i, sample in enumerate(self.samples):
            groups.setdefault(sample.get("source", "WIDER_FACE"), []).append(i)

        if self.sampling == "natural" or len(groups) < 2:
            return rng.permutation(total)
        if set(groups) != {"WIDER_FACE", "AFLW2000"}:
            raise ValueError(f"Resampling expects WIDER_FACE and AFLW2000, got {sorted(groups)}")

        share = 0.5 if self.sampling == "balanced" else self.aflw_weight
        if not 0.0 < share < 1.0:
            raise ValueError("AFLW sampling weight must be between 0 and 1")
        n_aflw = int(round(total * share))
        parts = []
        for source, count in (("AFLW2000", n_aflw), ("WIDER_FACE", total - n_aflw)):
            members = np.array(groups[source])
            repeats = -(-count // len(members))  # ceiling division
            stream = np.concatenate([rng.permutation(members) for _ in range(max(repeats, 1))])
            parts.append(stream[:count])
        return rng.permutation(np.concatenate(parts))

    def _image_path(self, sample: Dict[str, Any]) -> Path:
        if self.source_roots is None:
            return self.images_root / sample["image_path"]
        return self.source_roots[sample["source"]] / sample["image_path"]

    def _load_and_preprocess(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        sample = self.samples[index]
        img_path = self._image_path(sample)

        img = load_image(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not load dataset image: {img_path}")

        original_height, original_width = img.shape[:2]
        recorded_width = sample.get("original_width")
        recorded_height = sample.get("original_height")
        if (recorded_width is None) != (recorded_height is None):
            raise ValueError(
                f"Incomplete original image dimensions in annotations for {img_path}."
            )
        if (
            recorded_width is not None
            and recorded_height is not None
            and (
                recorded_width != original_width
                or recorded_height != original_height
            )
        ):
            raise ValueError(
                f"Image dimensions for {img_path} are "
                f"{original_width}x{original_height}, but the annotations record "
                f"{recorded_width}x{recorded_height}."
            )

        annotation_size = int(sample.get("target_size", config.INPUT_SIZE))
        if annotation_size <= 0:
            raise ValueError(
                f"Invalid annotation target_size for {img_path}: {annotation_size}"
            )
        boxes = [BoundingBox(x=b[0], y=b[1], w=b[2], h=b[3]) for b in sample["boxes"]]
        scale = config.INPUT_SIZE / annotation_size
        scaled_boxes = scale_boxes(
            boxes, scale, scale, config.INPUT_SIZE, config.INPUT_SIZE
        )
        resized = resize_image(img, config.INPUT_SIZE)
        normalized = normalize_image(resized)

        box_lists = [b.to_list() for b in scaled_boxes]
        targets = _make_targets(box_lists, self.max_faces_per_image)
        return normalized.astype(np.float32), targets

    def _py_load(self, index: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        image, targets = tf.py_function(
            func=self._load_and_preprocess,
            inp=[index],
            Tout=[tf.float32, tf.float32],
        )
        image.set_shape([config.INPUT_SIZE, config.INPUT_SIZE, 3])
        targets.set_shape([self.max_faces_per_image, 5])
        return image, targets

    def build(self, batch_size: int = config.BATCH_SIZE, shuffle: bool = True, augment: bool = True) -> tf.data.Dataset:
        indices = tf.data.Dataset.range(len(self.samples))

        if self.training and shuffle and self.source_roots is not None:
            # Multi-source data: full shuffle / resampling in numpy. A small
            # shuffle buffer would leave the sources poorly mixed.
            def order():
                yield from self.epoch_indices(self.epoch)

            indices = tf.data.Dataset.from_generator(
                order, output_signature=tf.TensorSpec(shape=(), dtype=tf.int64)
            ).apply(tf.data.experimental.assert_cardinality(len(self.samples)))
        elif self.training and shuffle:
            indices = indices.shuffle(buffer_size=min(1000, len(self.samples)), seed=config.SEED, reshuffle_each_iteration=True)

        ds = indices.map(self._py_load, num_parallel_calls=tf.data.AUTOTUNE)

        if self.training and augment:
            ds = ds.map(
                lambda img, tgt: (*apply_augmentation(img, tgt[:, 1:5]), tgt[:, 0:1]),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
            def reassemble(img, boxes, obj):
                targets = tf.concat([obj, boxes], axis=-1)
                return img, targets
            ds = ds.map(reassemble, num_parallel_calls=tf.data.AUTOTUNE)

        ds = ds.batch(batch_size, drop_remainder=False)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds


def get_training_dataset(batch_size: int = config.BATCH_SIZE, subset_size: Optional[int] = None) -> tf.data.Dataset:
    ds = FaceDetectionDataset(
        json_path=config.PROCESSED_TRAIN_JSON,
        images_root=config.WIDER_TRAIN_IMAGES,
        training=True,
        subset_size=subset_size or config.TRAIN_SUBSET_SIZE,
    )
    return ds.build(batch_size=batch_size, shuffle=True, augment=True)


def get_validation_dataset(batch_size: int = config.BATCH_SIZE, subset_size: Optional[int] = None) -> tf.data.Dataset:
    ds = FaceDetectionDataset(
        json_path=config.PROCESSED_VAL_JSON,
        images_root=config.WIDER_VAL_IMAGES,
        training=False,
        subset_size=subset_size or config.VAL_SUBSET_SIZE,
    )
    return ds.build(batch_size=batch_size, shuffle=False, augment=False)

def get_source_dataset(
    name: str,
    split: str,
    subset_size: Optional[int] = None,
    sampling: str = "natural",
    aflw_weight: float = config.AFLW_SAMPLING_WEIGHT,
) -> FaceDetectionDataset:
    """
    name  : "combined" or "aflw2000"
    split : "train", "val_wider" or "val_aflw"
    subset_size limits each source separately (for quick tests).
    """
    combined = {
        "train": config.COMBINED_TRAIN_JSON,
        "val_wider": config.COMBINED_VAL_WIDER_JSON,
        "val_aflw": config.COMBINED_VAL_AFLW_JSON,
    }
    aflw_only = {"train": config.AFLW_TRAIN_JSON, "val_aflw": config.AFLW_VAL_JSON}
    paths = {"combined": combined, "aflw2000": aflw_only}[name]
    training = split == "train"
    return FaceDetectionDataset(
        json_path=paths[split],
        images_root=config.PROJECT_ROOT,  # unused: source_roots takes precedence
        training=training,
        source_roots=config.SOURCE_TRAIN_ROOTS if training else config.SOURCE_VAL_ROOTS,
        subset_per_source=subset_size,
        sampling=sampling,
        aflw_weight=aflw_weight,
    )
