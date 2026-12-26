"""Randomly initialized lightweight residual embedding network (TensorFlow)."""
from __future__ import annotations

import tensorflow as tf


class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, channels: int, stride: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = tf.keras.layers.Conv2D(channels, 3, stride, padding="same", use_bias=False, kernel_initializer="he_normal")
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.conv2 = tf.keras.layers.Conv2D(channels, 3, 1, padding="same", use_bias=False, kernel_initializer="he_normal")
        self.bn2 = tf.keras.layers.BatchNormalization()
        self.projection = None
        self.stride = stride
        self.channels = channels
        self.act = tf.keras.layers.PReLU(shared_axes=[1, 2])

    def build(self, input_shape):
        if self.stride != 1 or int(input_shape[-1]) != self.channels:
            self.projection = tf.keras.Sequential([
                tf.keras.layers.Conv2D(self.channels, 1, self.stride, use_bias=False, kernel_initializer="he_normal"),
                tf.keras.layers.BatchNormalization(),
            ])
        super().build(input_shape)

    def call(self, x, training=False):
        residual = x if self.projection is None else self.projection(x, training=training)
        y = self.act(self.bn1(self.conv1(x), training=training))
        y = self.bn2(self.conv2(y), training=training)
        return self.act(y + residual)


class FaceEmbeddingModel(tf.keras.Model):
    """Residual CNN producing unit length embeddings from normalized RGB faces."""
    def __init__(self, embedding_dim: int = 512, width: float = 0.5, blocks=(2, 2, 2, 2), **kwargs):
        super().__init__(**kwargs)
        if embedding_dim <= 0 or width <= 0 or len(blocks) != 4 or min(blocks) < 1:
            raise ValueError("embedding_dim/width must be positive and blocks must contain four positive counts")
        self.embedding_dim = int(embedding_dim)
        channels = [max(8, int(x * width)) for x in (64, 128, 256, 512)]
        self.stem = tf.keras.Sequential([
            tf.keras.layers.Conv2D(channels[0], 3, 1, padding="same", use_bias=False, kernel_initializer="he_normal"),
            tf.keras.layers.BatchNormalization(), tf.keras.layers.PReLU(shared_axes=[1, 2]),
        ])
        self.stages = []
        for stage, (channel, count) in enumerate(zip(channels, blocks)):
            layers = []
            for block in range(count):
                stride = 2 if stage > 0 and block == 0 else 1
                layers.append(ResidualBlock(channel, stride, name=f"stage{stage + 1}_block{block + 1}"))
            self.stages.append(layers)
        self.pool = tf.keras.layers.GlobalAveragePooling2D()
        self.embedding = tf.keras.layers.Dense(self.embedding_dim, use_bias=False, kernel_initializer="he_normal")
        self.embedding_bn = tf.keras.layers.BatchNormalization(scale=False)

    def call(self, inputs, training=False):
        x = tf.cast(inputs, tf.float32)
        x = self.stem(x, training=training)
        for stage in self.stages:
            for block in stage:
                x = block(x, training=training)
        x = self.embedding_bn(self.embedding(self.pool(x)), training=training)
        return tf.math.l2_normalize(x, axis=1, epsilon=1e-10)


def build_model(embedding_dim: int = 512, width: float = 0.5, blocks=(2, 2, 2, 2)) -> FaceEmbeddingModel:
    model = FaceEmbeddingModel(embedding_dim=embedding_dim, width=width, blocks=blocks, name="face_embedding_cnn")
    model(tf.zeros((1, 112, 112, 3), dtype=tf.float32), training=False)
    return model
