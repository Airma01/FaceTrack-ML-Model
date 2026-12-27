"""TensorFlow ArcFace classification head with stable angular margin logits."""
from __future__ import annotations

import math
import tensorflow as tf


class ArcFaceHead(tf.keras.layers.Layer):
    def __init__(self, num_classes: int, embedding_dim: int = 512, margin: float = 0.5, scale: float = 64.0, easy_margin: bool = False, **kwargs):
        super().__init__(**kwargs)
        if num_classes < 2 or embedding_dim < 1:
            raise ValueError("ArcFace requires at least two classes and a positive embedding dimension")
        if not 0 <= margin < math.pi or scale <= 0:
            raise ValueError("margin must be in [0, pi) and scale must be positive")
        self.num_classes, self.embedding_dim = int(num_classes), int(embedding_dim)
        self.margin, self.scale, self.easy_margin = float(margin), float(scale), bool(easy_margin)
        self.cos_m = math.cos(self.margin)
        self.sin_m = math.sin(self.margin)
        self.threshold = math.cos(math.pi - self.margin)
        self.mm = math.sin(math.pi - self.margin) * self.margin

    def build(self, input_shape):
        self.kernel = self.add_weight(name="class_weights", shape=(self.embedding_dim, self.num_classes), initializer="glorot_uniform", trainable=True)
        super().build(input_shape)

    def call(self, embeddings, labels=None):
        x = tf.math.l2_normalize(tf.cast(embeddings, tf.float32), axis=1, epsilon=1e-10)
        w = tf.math.l2_normalize(tf.cast(self.kernel, tf.float32), axis=0, epsilon=1e-10)
        cosine = tf.clip_by_value(tf.matmul(x, w), -1.0 + 1e-7, 1.0 - 1e-7)
        if labels is None:
            return cosine * self.scale
        labels = tf.reshape(tf.cast(labels, tf.int32), [-1])
        tf.debugging.assert_greater_equal(labels, 0, message="ArcFace labels must be nonnegative")
        tf.debugging.assert_less(labels, self.num_classes, message="ArcFace label exceeds class count")
        sine = tf.sqrt(tf.maximum(1.0 - tf.square(cosine), 1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        if self.easy_margin:
            phi = tf.where(cosine > 0, phi, cosine)
        else:
            phi = tf.where(cosine > self.threshold, phi, cosine - self.mm)
        one_hot = tf.one_hot(labels, self.num_classes, dtype=tf.float32)
        return self.scale * (one_hot * phi + (1.0 - one_hot) * cosine)

    def loss(self, embeddings, labels):
        logits = self(embeddings, labels)
        return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True))
