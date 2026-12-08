"""
Data Augmentation (box-preserving)
"""

from __future__ import annotations

import tensorflow as tf
from typing import Tuple

import config


def random_horizontal_flip(image: tf.Tensor, boxes: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    def _flip(img, bxs):
        img = tf.image.flip_left_right(img)
        x, y, w, h = tf.unstack(bxs, axis=-1)
        new_x = tf.cast(config.INPUT_SIZE, tf.float32) - (x + w)
        valid = tf.cast(w > 0, tf.float32)
        new_x = new_x * valid
        bxs = tf.stack([new_x, y, w, h], axis=-1)
        return img, bxs

    do_flip = tf.random.uniform([]) < config.AUG_HORIZONTAL_FLIP_PROB
    image, boxes = tf.cond(do_flip, lambda: _flip(image, boxes), lambda: (image, boxes))
    return image, boxes


def random_brightness_contrast(image: tf.Tensor) -> tf.Tensor:
    image = tf.image.random_brightness(image, max_delta=config.AUG_BRIGHTNESS_MAX_DELTA)
    image = tf.image.random_contrast(image, lower=config.AUG_CONTRAST_LOWER, upper=config.AUG_CONTRAST_UPPER)
    return tf.clip_by_value(image, 0.0, 1.0)


def apply_augmentation(image: tf.Tensor, boxes: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    image, boxes = random_horizontal_flip(image, boxes)
    image = random_brightness_contrast(image)
    return image, boxes