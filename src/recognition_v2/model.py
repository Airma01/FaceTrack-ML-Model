"""Small custom residual CNN, initialized from scratch."""
from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="recognition_v2")
class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, channels: int, stride: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.channels, self.stride = channels, stride
        self.conv1 = tf.keras.layers.Conv2D(channels, 3, stride, padding="same", use_bias=False, kernel_initializer="he_normal")
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.conv2 = tf.keras.layers.Conv2D(channels, 3, padding="same", use_bias=False, kernel_initializer="he_normal")
        self.bn2 = tf.keras.layers.BatchNormalization()
        self.act = tf.keras.layers.ReLU()
        self.skip = None

    def build(self, shape):
        if self.stride != 1 or int(shape[-1]) != self.channels:
            self.skip = tf.keras.Sequential([tf.keras.layers.Conv2D(self.channels, 1, self.stride, use_bias=False), tf.keras.layers.BatchNormalization()])
        super().build(shape)

    def call(self, x, training=False):
        residual = x if self.skip is None else self.skip(x, training=training)
        y = self.act(self.bn1(self.conv1(x), training=training))
        y = self.bn2(self.conv2(y), training=training)
        return self.act(y + residual)

    def get_config(self):
        return {**super().get_config(), "channels": self.channels, "stride": self.stride}


@tf.keras.utils.register_keras_serializable(package="recognition_v2")
class FaceEmbeddingModel(tf.keras.Model):
    def __init__(self, embedding_dim: int = 512, width: float = 0.5, blocks=(1, 1, 1, 1), **kwargs):
        super().__init__(**kwargs)
        if embedding_dim < 1 or width <= 0 or len(blocks) != 4 or min(blocks) < 1:
            raise ValueError("Invalid embedding dimension, width, or block configuration")
        self.embedding_dim = embedding_dim
        self.width = float(width)
        self.blocks = tuple(blocks)
        channels = [max(16, int(c * width)) for c in (32, 64, 128, 256)]
        self.stem = tf.keras.Sequential([tf.keras.layers.Conv2D(channels[0], 3, padding="same", use_bias=False), tf.keras.layers.BatchNormalization(), tf.keras.layers.ReLU()])
        self.stages = []
        for index, (channel, count) in enumerate(zip(channels, self.blocks)):
            stage = tf.keras.Sequential(
                [
                    ResidualBlock(channel, 2 if index > 0 and j == 0 else 1, name=f"stage{index + 1}_block{j + 1}")
                    for j in range(count)
                ],
                name=f"stage{index + 1}",
            )
            setattr(self, f"stage_{index + 1}", stage)
            self.stages.append(stage)
        self.pool = tf.keras.layers.GlobalAveragePooling2D()
        self.projection = tf.keras.layers.Dense(embedding_dim, use_bias=False, kernel_initializer="he_normal")
        self.projection_bn = tf.keras.layers.BatchNormalization(scale=False)

    def call(self, inputs, training=False):
        x = self.stem(tf.cast(inputs, tf.float32), training=training)
        for stage in self.stages:
            x = stage(x, training=training)
        return tf.math.l2_normalize(self.projection_bn(self.projection(self.pool(x)), training=training), axis=1, epsilon=1e-10)

    def get_config(self):
        return {
            **super().get_config(),
            "embedding_dim": self.embedding_dim,
            "width": self.width,
            "blocks": self.blocks,
        }


def build_model(embedding_dim: int = 512, width: float = 0.5, blocks=(1, 1, 1, 1)):
    model = FaceEmbeddingModel(embedding_dim, width, blocks, name="recognition_v2_embedding")
    model(tf.zeros((1, 112, 112, 3)), training=False)
    return model
