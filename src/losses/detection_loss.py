"""
Detection Loss (BCE objectness + Smooth-L1 boxes)

Loss components
---------------
1. Objectness (binary cross-entropy on logits)
   - Positive cells: all positive cells contribute.
   - Hard negatives: up to neg_pos_ratio * num_pos (min min_negatives)
     hardest negative cells (highest BCE) are selected.
   - Soft background: a small weight is applied to *all* remaining
     negative cells so every background cell receives a non-zero gradient.
   - When an image has zero positive faces, only the soft-background
     term + min_negatives hard negatives are used; the normalizer is 1.

2. Box regression (Smooth L1)
   - Applied only on positive cells, averaged by number of positives.

Default weights
---------------
obj_weight          = 1.0
box_weight          = 5.0
neg_pos_ratio       = 5.0   (hard-negative mining ratio)
min_negatives       = 10
bg_weight           = 0.05  (soft weight on every negative cell)
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import losses


class DetectionLoss(losses.Loss):
    def __init__(
        self,
        obj_weight: float = 1.0,
        box_weight: float = 5.0,
        neg_pos_ratio: float = 5.0,
        min_negatives: int = 10,
        bg_weight: float = 0.05,
        name: str = "detection_loss",
    ):
        super().__init__(name=name)
        if neg_pos_ratio < 0:
            raise ValueError("neg_pos_ratio must be non-negative.")
        if min_negatives < 0:
            raise ValueError("min_negatives must be non-negative.")
        if bg_weight < 0:
            raise ValueError("bg_weight must be non-negative.")
        self.obj_weight = float(obj_weight)
        self.box_weight = float(box_weight)
        self.neg_pos_ratio = float(neg_pos_ratio)
        self.min_negatives = int(min_negatives)
        self.bg_weight = float(bg_weight)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        tf.debugging.assert_all_finite(y_true, "Detection targets must be finite.")
        tf.debugging.assert_all_finite(y_pred, "Detection predictions must be finite.")

        batch_size = tf.shape(y_true)[0]
        # Flatten spatial grid → (B, G*G)
        obj_true = tf.reshape(y_true[..., 0], [batch_size, -1])
        obj_logits = tf.reshape(y_pred[..., 0], [batch_size, -1])
        box_true = tf.reshape(y_true[..., 1:5], [batch_size, -1, 4])
        box_pred = tf.reshape(y_pred[..., 1:5], [batch_size, -1, 4])

        pos_mask = obj_true > 0.5
        # Numerically stable BCE on logits
        bce = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=obj_true, logits=obj_logits
        )

        # Smooth-L1 per cell (sum over the 4 box channels)
        box_diff = box_true - box_pred
        abs_diff = tf.abs(box_diff)
        smooth_l1 = tf.where(
            abs_diff < 1.0, 0.5 * tf.square(box_diff), abs_diff - 0.5
        )
        box_cell_loss = tf.reduce_sum(smooth_l1, axis=-1)  # (B, G*G)

        def loss_for_image(args):
            image_pos_mask, image_bce, image_box_loss = args
            num_pos = tf.reduce_sum(tf.cast(image_pos_mask, tf.float32))
            num_neg = tf.reduce_sum(tf.cast(~image_pos_mask, tf.int32))

            # ---- Positive objectness ----
            positive_loss = tf.reduce_sum(
                tf.where(image_pos_mask, image_bce, 0.0)
            )

            # ---- Hard-negative mining ----
            negative_indices = tf.cast(
                tf.reshape(tf.where(~image_pos_mask), [-1]), tf.int32
            )
            # Guard: if there are no negatives (degenerate), skip
            has_neg = tf.greater(num_neg, 0)

            def _hard_neg():
                neg_bce = tf.gather(image_bce, negative_indices)
                sorted_order = tf.argsort(
                    neg_bce, direction="DESCENDING", stable=True
                )
                # When num_pos == 0 we still take min_negatives hard negatives
                desired = tf.maximum(
                    tf.cast(
                        tf.math.ceil(self.neg_pos_ratio * num_pos), tf.int32
                    ),
                    self.min_negatives,
                )
                num_hard = tf.minimum(num_neg, desired)
                selected = tf.gather(negative_indices, sorted_order[:num_hard])
                hard_loss = tf.reduce_sum(tf.gather(image_bce, selected))
                return hard_loss, selected

            def _no_neg():
                return tf.constant(0.0), tf.zeros([0], dtype=tf.int32)

            hard_neg_loss, selected_indices = tf.cond(
                has_neg, _hard_neg, _no_neg
            )

            # ---- Soft background loss on *all* negatives ----
            # Gives every background cell a small gradient so the head
            # cannot freely saturate to high objectness.
            soft_bg_loss = self.bg_weight * tf.reduce_sum(
                tf.where(~image_pos_mask, image_bce, 0.0)
            )

            # ---- Combine objectness ----
            # Normalizer: at least 1 so zero-positive images are stable
            normalizer = tf.maximum(num_pos, 1.0)
            image_objectness_loss = (
                positive_loss + hard_neg_loss + soft_bg_loss
            ) / normalizer

            # ---- Box regression (positives only) ----
            image_box_loss = (
                tf.reduce_sum(
                    tf.where(image_pos_mask, image_box_loss, 0.0)
                )
                / normalizer
            )
            return image_objectness_loss, image_box_loss

        objectness_loss, box_loss = tf.map_fn(
            loss_for_image,
            (pos_mask, bce, box_cell_loss),
            fn_output_signature=(tf.float32, tf.float32),
        )

        # Per-sample losses → Keras will reduce according to reduction setting
        total = self.obj_weight * objectness_loss + self.box_weight * box_loss
        # Guard against any residual NaN/Inf
        total = tf.where(tf.math.is_finite(total), total, tf.zeros_like(total))
        return total

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "obj_weight": self.obj_weight,
            "box_weight": self.box_weight,
            "neg_pos_ratio": self.neg_pos_ratio,
            "min_negatives": self.min_negatives,
            "bg_weight": self.bg_weight,
        })
        return cfg


def get_detection_loss() -> DetectionLoss:
    """Factory used by the training script."""
    return DetectionLoss(
        obj_weight=1.0,
        box_weight=5.0,
        neg_pos_ratio=5.0,
        min_negatives=10,
        bg_weight=0.05,
    )
