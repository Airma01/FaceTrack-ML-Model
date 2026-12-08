"""
Detection Loss (BCE + Smooth L1)
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import losses

import config


class DetectionLoss(losses.Loss):
    def __init__(self, obj_weight: float = 1.0, box_weight: float = 5.0, neg_pos_ratio: float = 3.0, name: str = "detection_loss"):
        super().__init__(name=name)
        self.obj_weight = obj_weight
        self.box_weight = box_weight
        self.neg_pos_ratio = neg_pos_ratio

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        obj_true = y_true[..., 0]
        obj_pred = y_pred[..., 0]

        pos_mask = tf.cast(obj_true > 0.5, tf.float32)
        neg_mask = 1.0 - pos_mask
        num_pos = tf.reduce_sum(pos_mask) + 1e-6

        bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=obj_true, logits=obj_pred)
        pos_loss = tf.reduce_sum(bce * pos_mask)
        neg_loss = tf.reduce_sum(bce * neg_mask)
        neg_loss = tf.minimum(neg_loss, self.neg_pos_ratio * pos_loss)
        obj_loss = (pos_loss + neg_loss) / num_pos

        box_true = y_true[..., 1:5]
        box_pred = y_pred[..., 1:5]
        box_diff = box_true - box_pred
        abs_diff = tf.abs(box_diff)
        smooth_l1 = tf.where(abs_diff < 1.0, 0.5 * tf.square(box_diff), abs_diff - 0.5)
        box_loss = tf.reduce_sum(smooth_l1 * pos_mask[..., tf.newaxis]) / num_pos

        return self.obj_weight * obj_loss + self.box_weight * box_loss

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"obj_weight": self.obj_weight, "box_weight": self.box_weight, "neg_pos_ratio": self.neg_pos_ratio})
        return cfg


def get_detection_loss() -> DetectionLoss:
    return DetectionLoss(obj_weight=1.0, box_weight=5.0, neg_pos_ratio=3.0)