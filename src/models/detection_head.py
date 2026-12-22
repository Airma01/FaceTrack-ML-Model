"""
Detection Head
==============
Produces a (H, W, 5) tensor:
  channel 0  – objectness logit
  channels 1-4 – box encoding (tx, ty, tw, th)

Objectness bias is initialised so that the prior probability of a face
in any cell is approximately 0.01 (YOLO-style).  This prevents the
network from starting with saturated high objectness and makes early
training far more stable.
"""

from __future__ import annotations

import math

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, initializers

import config


class ObjectnessBiasInitializer(initializers.Initializer):
    """
    Sets the bias of the objectness channel so that
        sigmoid(bias) ≈ prior
    Box-channel biases remain zero.
    """

    def __init__(self, prior: float = 0.01, num_channels: int = 5):
        if not (0.0 < prior < 1.0):
            raise ValueError("prior must be in (0, 1)")
        self.prior = float(prior)
        self.num_channels = int(num_channels)
        # logit(prior)
        self.obj_bias = -math.log((1.0 - prior) / prior)

    def __call__(self, shape, dtype=None, **kwargs):
        # shape is (5,) for a 1×1 conv with 5 filters
        bias = np.zeros(shape, dtype=np.float32)
        # channel 0 = objectness
        bias[0] = self.obj_bias
        return tf.constant(bias, dtype=dtype or tf.float32)

    def get_config(self):
        return {"prior": self.prior, "num_channels": self.num_channels}


def build_detection_head(
    feature_map: tf.Tensor,
    name: str = "detection_head",
    objectness_prior: float = 0.01,
) -> tf.Tensor:
    """
    Build the detection head on top of a feature map.

    Parameters
    ----------
    feature_map : Tensor
        Backbone output, expected spatial size GRID_SIZE × GRID_SIZE.
    objectness_prior : float
        Desired initial face probability per cell (default 0.01).
    """
    x = layers.Conv2D(
        128, 3, padding="same", activation="relu",
        kernel_initializer="he_normal", name=f"{name}_conv1",
    )(feature_map)
    x = layers.Conv2D(
        64, 3, padding="same", activation="relu",
        kernel_initializer="he_normal", name=f"{name}_conv2",
    )(x)

    # Final 1×1 prediction layer – objectness bias initialised to low prior
    predictions = layers.Conv2D(
        5, 1, padding="same", activation=None,
        kernel_initializer="he_normal",
        bias_initializer=ObjectnessBiasInitializer(prior=objectness_prior),
        name=f"{name}_pred",
    )(x)
    return predictions


# Saved .keras files refer to the initializer by class name. Registering it here
# lets load_model() reload them; the architecture and file format are unchanged.
tf.keras.utils.get_custom_objects()["ObjectnessBiasInitializer"] = ObjectnessBiasInitializer
