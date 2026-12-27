"""ArcFace classification head for identity supervised training."""
from __future__ import annotations

import math

import tensorflow as tf


class ArcFaceHead(tf.keras.layers.Layer):
    def __init__(self, num_classes: int, embedding_dim: int = 512, margin: float = 0.5, scale: float = 64.0, **kwargs):
        super().__init__(**kwargs)
        if num_classes < 2 or embedding_dim < 1 or not 0 <= margin < math.pi or scale <= 0:
            raise ValueError("ArcFace requires >=2 classes, positive dimensions and scale, and margin in [0, pi)")
        self.num_classes, self.embedding_dim = int(num_classes), int(embedding_dim)
        self.margin, self.scale = float(margin), float(scale)

    def build(self, input_shape):
        self.kernel = self.add_weight(name="class_weights", shape=(self.embedding_dim, self.num_classes), initializer="glorot_uniform", trainable=True)
        super().build(input_shape)

    def call(self, embeddings, labels=None):
        x = tf.math.l2_normalize(tf.cast(embeddings, tf.float32), axis=1)
        w = tf.math.l2_normalize(tf.cast(self.kernel, tf.float32), axis=0)
        cosine = tf.clip_by_value(tf.matmul(x, w), -1.0 + 1e-7, 1.0 - 1e-7)
        if labels is None:
            return cosine * self.scale
        labels = tf.reshape(tf.cast(labels, tf.int32), [-1])
        tf.debugging.assert_greater_equal(labels, 0)
        tf.debugging.assert_less(labels, self.num_classes)
        phi = cosine * math.cos(self.margin) - tf.sqrt(tf.maximum(1.0 - tf.square(cosine), 1e-7)) * math.sin(self.margin)
        cutoff = math.cos(math.pi - self.margin)
        phi = tf.where(cosine > cutoff, phi, cosine - math.sin(math.pi - self.margin) * self.margin)
        mask = tf.one_hot(labels, self.num_classes, dtype=tf.float32)
        return self.scale * (mask * phi + (1.0 - mask) * cosine)

    def loss(self, embeddings, labels):
        return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, self(embeddings, labels), from_logits=True))
