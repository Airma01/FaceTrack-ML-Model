"""
Detection Head
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, Model

import config


def build_detection_head(feature_map: tf.Tensor, name: str = "detection_head") -> tf.Tensor:
    x = layers.Conv2D(128, 3, padding="same", activation="relu",
                      kernel_initializer="he_normal", name=f"{name}_conv1")(feature_map)
    x = layers.Conv2D(64, 3, padding="same", activation="relu",
                      kernel_initializer="he_normal", name=f"{name}_conv2")(x)
    predictions = layers.Conv2D(5, 1, padding="same", activation=None,
                                kernel_initializer="he_normal", name=f"{name}_pred")(x)
    return predictions