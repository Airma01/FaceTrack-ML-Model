"""
Detection Loss (BCE + Smooth L1)
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import losses

class DetectionLoss(losses.Loss):
    def __init__(
        self,
        obj_weight: float = 1.0,
        box_weight: float = 5.0,
        neg_pos_ratio: float = 3.0,
        min_negatives: int = 1,
        name: str = "detection_loss",
    ):
        super().__init__(name=name)
        if neg_pos_ratio < 0:
            raise ValueError("neg_pos_ratio must be non-negative.")
        if min_negatives < 0:
            raise ValueError("min_negatives must be non-negative.")
        self.obj_weight = obj_weight
        self.box_weight = box_weight
        self.neg_pos_ratio = neg_pos_ratio
        self.min_negatives = min_negatives

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        tf.debugging.assert_all_finite(y_true, "Detection targets must be finite.")
        tf.debugging.assert_all_finite(y_pred, "Detection predictions must be finite.")

        batch_size = tf.shape(y_true)[0]
        obj_true = tf.reshape(y_true[..., 0], [batch_size, -1])
        obj_logits = tf.reshape(y_pred[..., 0], [batch_size, -1])
        box_true = tf.reshape(y_true[..., 1:5], [batch_size, -1, 4])
        box_pred = tf.reshape(y_pred[..., 1:5], [batch_size, -1, 4])

        pos_mask = obj_true > 0.5
        bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=obj_true, logits=obj_logits)
        box_diff = box_true - box_pred
        abs_diff = tf.abs(box_diff)
        smooth_l1 = tf.where(abs_diff < 1.0, 0.5 * tf.square(box_diff), abs_diff - 0.5)
        box_cell_loss = tf.reduce_sum(smooth_l1, axis=-1)

        def loss_for_image(args):
            image_pos_mask, image_bce, image_box_loss = args
            num_pos = tf.reduce_sum(tf.cast(image_pos_mask, tf.float32))
            num_neg = tf.reduce_sum(tf.cast(~image_pos_mask, tf.int32))
            positive_loss = tf.reduce_sum(
                tf.where(image_pos_mask, image_bce, 0.0)
            )

            negative_indices = tf.cast(
                tf.reshape(tf.where(~image_pos_mask), [-1]), tf.int32
            )
            sorted_order = tf.argsort(
                tf.gather(image_bce, negative_indices),
                direction="DESCENDING",
                stable=True,
            )
            num_hard_negatives = tf.minimum(
                num_neg,
                tf.maximum(
                    tf.cast(tf.math.ceil(self.neg_pos_ratio * num_pos), tf.int32),
                    self.min_negatives,
                ),
            )
            selected_indices = tf.gather(
                negative_indices, sorted_order[:num_hard_negatives]
            )
            negative_loss = tf.reduce_sum(tf.gather(image_bce, selected_indices))
            normalizer = tf.maximum(num_pos, 1.0)

            image_box_loss = tf.reduce_sum(
                tf.where(image_pos_mask, image_box_loss, 0.0)
            ) / normalizer
            image_objectness_loss = (positive_loss + negative_loss) / normalizer
            return image_objectness_loss, image_box_loss

        objectness_loss, box_loss = tf.map_fn(
            loss_for_image,
            (pos_mask, bce, box_cell_loss),
            fn_output_signature=(tf.float32, tf.float32),
        )
        return (
            self.obj_weight * objectness_loss
            + self.box_weight * box_loss
        )

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "obj_weight": self.obj_weight,
            "box_weight": self.box_weight,
            "neg_pos_ratio": self.neg_pos_ratio,
            "min_negatives": self.min_negatives,
        })
        return cfg


def get_detection_loss() -> DetectionLoss:
    return DetectionLoss(
        obj_weight=1.0, box_weight=5.0, neg_pos_ratio=3.0, min_negatives=1
    )