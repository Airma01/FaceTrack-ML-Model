"""
Stage 2 – TensorFlow Dataset Loader
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List

import numpy as np
import tensorflow as tf

import config
from src.data.data_augmentation import apply_augmentation
from src.preprocessing.image_preprocessor import load_image, resize_with_boxes, normalize_image
from src.preprocessing.annotation_parser import BoundingBox

logger = logging.getLogger(__name__)


def _load_json(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_targets(boxes: List[List[float]], max_faces: int) -> np.ndarray:
    targets = np.zeros((max_faces, 5), dtype=np.float32)
    n = min(len(boxes), max_faces)
    for i in range(n):
        x, y, w, h = boxes[i]
        if w > 0 and h > 0:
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
    ):
        self.json_path = json_path
        self.images_root = images_root
        self.training = training

        if not json_path.is_file():
            raise FileNotFoundError(
                f"Processed annotation file not found: {json_path}\n"
                "Run Stage 1 first:  python -m src.preprocessing.prepare_dataset"
            )

        self.samples = _load_json(json_path)
        if subset_size is not None and subset_size < len(self.samples):
            self.samples = self.samples[:subset_size]

        logger.info("Loaded %d samples from %s (training=%s)", len(self.samples), json_path.name, training)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_and_preprocess(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        sample = self.samples[index]
        img_path = self.images_root / sample["image_path"]

        img = load_image(img_path)
        if img is None:
            img = np.zeros((config.INPUT_SIZE, config.INPUT_SIZE, 3), dtype=np.float32)
            targets = np.zeros((config.MAX_FACES_PER_IMAGE, 5), dtype=np.float32)
            return img, targets

        boxes = [BoundingBox(x=b[0], y=b[1], w=b[2], h=b[3]) for b in sample["boxes"]]
        resized, scaled_boxes = resize_with_boxes(img, boxes, config.INPUT_SIZE)
        normalized = normalize_image(resized)

        box_lists = [b.to_list() for b in scaled_boxes]
        targets = _make_targets(box_lists, config.MAX_FACES_PER_IMAGE)
        return normalized.astype(np.float32), targets

    def _py_load(self, index: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        image, targets = tf.py_function(
            func=self._load_and_preprocess,
            inp=[index],
            Tout=[tf.float32, tf.float32],
        )
        image.set_shape([config.INPUT_SIZE, config.INPUT_SIZE, 3])
        targets.set_shape([config.MAX_FACES_PER_IMAGE, 5])
        return image, targets

    def build(self, batch_size: int = config.BATCH_SIZE, shuffle: bool = True, augment: bool = True) -> tf.data.Dataset:
        indices = tf.data.Dataset.range(len(self.samples))

        if self.training and shuffle:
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