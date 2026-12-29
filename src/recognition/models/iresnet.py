"""TensorFlow implementation of the project-selected bottleneck IResNet50.

This is the requested bottleneck variant with stage depths [3, 4, 14, 3].
ArcFace's widely used canonical IResNet50 uses two-convolution IR basic blocks
for these depths; this project explicitly selects three-convolution bottleneck
blocks instead. Channels below are bottleneck widths and have expansion 4.
All weights use random He initialization. No recognition weights are loaded.
"""
from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="recognition")
class BottleneckBlock(tf.keras.layers.Layer):
    """1x1, 3x3, 1x1 bottleneck residual unit with expansion four."""

    expansion = 4

    def __init__(self, channels: int, stride: int = 1, **kwargs):
        super().__init__(**kwargs)
        if channels < 1 or stride not in (1, 2):
            raise ValueError("channels must be positive and stride must be 1 or 2")
        self.channels = int(channels)
        self.stride = int(stride)
        output_channels = self.channels * self.expansion
        init = "he_normal"
        self.conv1 = tf.keras.layers.Conv2D(channels, 1, use_bias=False, kernel_initializer=init)
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.act1 = tf.keras.layers.PReLU(shared_axes=[1, 2])
        self.conv2 = tf.keras.layers.Conv2D(channels, 3, strides=stride, padding="same", use_bias=False, kernel_initializer=init)
        self.bn2 = tf.keras.layers.BatchNormalization()
        self.act2 = tf.keras.layers.PReLU(shared_axes=[1, 2])
        self.conv3 = tf.keras.layers.Conv2D(output_channels, 1, use_bias=False, kernel_initializer=init)
        self.bn3 = tf.keras.layers.BatchNormalization()
        self.output_channels = output_channels
        self.shortcut_conv = None
        self.shortcut_bn = None

    def build(self, input_shape):
        if self.stride != 1 or int(input_shape[-1]) != self.output_channels:
            self.shortcut_conv = tf.keras.layers.Conv2D(
                self.output_channels, 1, strides=self.stride, use_bias=False,
                kernel_initializer="he_normal", name="shortcut_conv",
            )
            self.shortcut_bn = tf.keras.layers.BatchNormalization(name="shortcut_bn")
        super().build(input_shape)

    def call(self, inputs, training=False):
        shortcut = inputs
        if self.shortcut_conv is not None:
            shortcut = self.shortcut_bn(self.shortcut_conv(shortcut), training=training)
        x = self.act1(self.bn1(self.conv1(inputs), training=training))
        x = self.act2(self.bn2(self.conv2(x), training=training))
        x = self.bn3(self.conv3(x), training=training)
        return x + shortcut

    def get_config(self):
        return {**super().get_config(), "channels": self.channels, "stride": self.stride}


@tf.keras.utils.register_keras_serializable(package="recognition")
class IResNet(tf.keras.Model):
    """Bottleneck residual backbone returning normalized face embeddings."""

    def __init__(self, embedding_dim: int = 512, blocks=(3, 4, 14, 3), **kwargs):
        super().__init__(**kwargs)
        if embedding_dim < 1 or len(blocks) != 4 or min(blocks) < 1:
            raise ValueError("embedding_dim must be positive and blocks must contain four positive counts")
        self.embedding_dim = int(embedding_dim)
        self.blocks = tuple(int(n) for n in blocks)
        self.stage_channels = (64, 128, 256, 512)
        self.stem_conv = tf.keras.layers.Conv2D(64, 3, 1, padding="same", use_bias=False, kernel_initializer="he_normal")
        self.stem_bn = tf.keras.layers.BatchNormalization()
        self.stem_prelu = tf.keras.layers.PReLU(shared_axes=[1, 2])
        self.stages = []
        for stage_index, (channels, count) in enumerate(zip(self.stage_channels, self.blocks)):
            stage = tf.keras.Sequential(name=f"stage{stage_index + 1}")
            for block_index in range(count):
                # The first unit halves spatial resolution at each stage.
                stride = 2 if block_index == 0 else 1
                stage.add(BottleneckBlock(channels, stride, name=f"block{block_index + 1}"))
            self.stages.append(stage)
        self.output_bn = tf.keras.layers.BatchNormalization()
        self.dropout = tf.keras.layers.Dropout(0.0)
        self.pool = tf.keras.layers.GlobalAveragePooling2D()
        self.projection = tf.keras.layers.Dense(embedding_dim, use_bias=False, kernel_initializer="he_normal")
        self.embedding_bn = tf.keras.layers.BatchNormalization(scale=False)

    def call(self, inputs, training=False):
        x = tf.cast(inputs, tf.float32)
        x = self.stem_prelu(self.stem_bn(self.stem_conv(x), training=training))
        for stage in self.stages:
            x = stage(x, training=training)
        x = self.output_bn(x, training=training)
        x = self.dropout(x, training=training)
        x = self.embedding_bn(self.projection(self.pool(x)), training=training)
        return tf.math.l2_normalize(x, axis=1, epsilon=1e-10)

    def get_config(self):
        return {**super().get_config(), "embedding_dim": self.embedding_dim, "blocks": self.blocks}


def iresnet50(embedding_dim: int = 512, input_shape=(112, 112, 3), name="iresnet50_embedding") -> IResNet:
    """Construct the configured 112x112 RGB bottleneck IResNet50 variant."""
    model = IResNet(embedding_dim=embedding_dim, blocks=(3, 4, 14, 3), name=name)
    model(tf.zeros((1, *input_shape), dtype=tf.float32), training=False)
    return model
