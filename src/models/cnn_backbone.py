"""
Custom CNN Backbone (from scratch)
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, Model

import config


def conv_block(x: tf.Tensor, filters: int, kernel_size: int = 3, name: str = "") -> tf.Tensor:
    x = layers.Conv2D(filters, kernel_size=kernel_size, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.ReLU(name=f"{name}_relu")(x)
    return x


def build_backbone(input_shape: tuple = config.get_input_shape(), name: str = "cnn_backbone") -> Model:
    inputs = layers.Input(shape=input_shape, name="image_input")

    x = conv_block(inputs, 32, name="block1")
    x = layers.MaxPooling2D(2, name="block1_pool")(x)

    x = conv_block(x, 64, name="block2")
    x = layers.MaxPooling2D(2, name="block2_pool")(x)

    x = conv_block(x, 128, name="block3")
    x = layers.MaxPooling2D(2, name="block3_pool")(x)

    x = conv_block(x, 192, name="block4")
    x = layers.MaxPooling2D(2, name="block4_pool")(x)

    x = conv_block(x, 256, name="block5")
    x = layers.MaxPooling2D(2, name="block5_pool")(x)   # → 10×10×256

    return Model(inputs=inputs, outputs=x, name=name)