import unittest

import numpy as np
import tensorflow as tf

import config
from src.data.dataset_loader import _make_targets
from src.evaluation.metrics import (
    box_iou,
    compute_average_precision,
    match_predictions,
)
from src.evaluation.evaluate import compute_metrics
from src.losses.detection_loss import DetectionLoss
from src.models.face_detector import (
    decode_predictions,
    encode_boxes_to_grid,
    nms,
)


class TargetEncodingTests(unittest.TestCase):
    def test_target_encoding_uses_center_cell_and_log_pixel_sizes(self):
        boxes = np.array([[48.0, 64.0, 32.0, 40.0]], dtype=np.float32)

        target = encode_boxes_to_grid(boxes)

        self.assertEqual(int(np.count_nonzero(target[..., 0])), 1)
        row, col = np.argwhere(target[..., 0] > 0.5)[0]
        self.assertEqual((row, col), (2, 2))
        self.assertAlmostEqual(float(target[row, col, 1]), 0.0, places=6)
        self.assertAlmostEqual(float(target[row, col, 2]), 0.625, places=6)
        self.assertAlmostEqual(float(target[row, col, 3]), np.log(32 / 320), places=6)
        self.assertAlmostEqual(float(target[row, col, 4]), np.log(40 / 320), places=6)

    def test_target_decode_round_trip(self):
        box = np.array([[48.0, 64.0, 32.0, 40.0]], dtype=np.float32)
        target = encode_boxes_to_grid(box)
        predictions = target[np.newaxis].copy()
        predictions[..., 0] = -20.0
        row, col = np.argwhere(target[..., 0] > 0.5)[0]
        predictions[0, row, col, 0] = 20.0

        decoded = decode_predictions(predictions, conf_threshold=0.9)[0]

        self.assertEqual(decoded.shape, (1, 5))
        np.testing.assert_allclose(decoded[0, :4], box[0], atol=1e-4)
        self.assertAlmostEqual(float(decoded[0, 4]), 1.0, places=6)

    def test_round_trip_preserves_subpixel_face_dimensions(self):
        box = np.array([[100.0, 100.0, 0.5, 4.0]], dtype=np.float32)
        target = encode_boxes_to_grid(box)
        predictions = target[np.newaxis].copy()
        predictions[..., 0] = -20.0
        row, col = np.argwhere(target[..., 0] > 0.5)[0]
        predictions[0, row, col, 0] = 20.0

        decoded = decode_predictions(predictions, conf_threshold=0.9)[0]

        self.assertEqual(len(decoded), 1)
        np.testing.assert_allclose(decoded[0, :4], box[0], atol=1e-4)

    def test_multiple_faces_in_one_cell_keep_largest_and_report_drop(self):
        boxes = np.array([
            [50.0, 50.0, 10.0, 10.0],
            [48.0, 48.0, 20.0, 20.0],
        ], dtype=np.float32)

        target, dropped = encode_boxes_to_grid(
            boxes, return_collision_count=True
        )

        self.assertEqual(dropped, 1)
        row, col = np.argwhere(target[..., 0] > 0.5)[0]
        np.testing.assert_allclose(target[row, col, 1:3], [0.8125, 0.8125])
        self.assertAlmostEqual(float(target[row, col, 3]), np.log(20 / 320), places=6)

    def test_face_limit_fails_instead_of_truncating(self):
        with self.assertRaisesRegex(ValueError, "refusing to drop faces"):
            _make_targets(
                [[0.0, 0.0, 2.0, 2.0]] * (config.MAX_FACES_PER_IMAGE + 1),
                config.MAX_FACES_PER_IMAGE,
            )

    def test_resize_scales_xywh_independently(self):
        from src.preprocessing.annotation_parser import BoundingBox
        from src.preprocessing.image_preprocessor import (
            boxes_to_array,
            resize_with_boxes,
        )

        image = np.zeros((40, 80, 3), dtype=np.uint8)
        _, scaled = resize_with_boxes(
            image, [BoundingBox(x=1, y=2, w=3, h=4)], target_size=320
        )

        np.testing.assert_allclose(scaled[0].to_list(), [4, 16, 12, 32])
        with self.assertRaisesRegex(ValueError, "refusing to drop faces"):
            boxes_to_array(scaled * 3, max_faces=2)


class MetricTests(unittest.TestCase):
    def test_box_iou_known_values(self):
        a = np.array([0.0, 0.0, 100.0, 100.0])
        b = np.array([50.0, 50.0, 100.0, 100.0])
        self.assertAlmostEqual(box_iou(a, a), 1.0)
        self.assertAlmostEqual(box_iou(a, b), 1.0 / 7.0)

    def test_nms_suppresses_overlap_and_respects_max_detections(self):
        boxes = np.array([
            [10, 10, 50, 50, 0.9],
            [15, 15, 50, 50, 0.8],
            [200, 200, 30, 30, 0.7],
        ], dtype=np.float32)

        kept = nms(boxes, iou_threshold=0.3, max_detections=1)

        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(float(kept[0, 4]), 0.9, places=6)

    def test_matching_does_not_match_one_ground_truth_twice(self):
        prediction = np.array([
            [0.0, 0.0, 10.0, 10.0, 0.9],
            [0.0, 0.0, 10.0, 10.0, 0.8],
        ])
        ground_truth = np.array([[0.0, 0.0, 10.0, 10.0]])

        tp, fp, fn, _ = match_predictions(prediction, ground_truth)

        self.assertEqual((tp, fp, fn), (1, 1, 0))

    def test_prediction_confidence_is_sigmoid_of_logit(self):
        prediction = np.zeros((1, 1, 1, 5), dtype=np.float32)
        prediction[0, 0, 0] = [0.0, 0.5, 0.5, np.log(0.25), np.log(0.25)]

        decoded = decode_predictions(
            prediction, conf_threshold=0.49, input_size=32, grid_size=1
        )[0]

        self.assertEqual(len(decoded), 1)
        self.assertAlmostEqual(float(decoded[0, 4]), 0.5, places=6)

    def test_average_precision_uses_confidence_ranked_one_to_one_matching(self):
        ground_truth = [np.array([[0.0, 0.0, 10.0, 10.0]])]
        predictions = [np.array([
            [20.0, 20.0, 5.0, 5.0, 0.9],
            [0.0, 0.0, 10.0, 10.0, 0.8],
        ])]

        ap, precisions, recalls = compute_average_precision(
            predictions, ground_truth, iou_threshold=0.5
        )

        self.assertAlmostEqual(ap, 0.5, places=6)
        np.testing.assert_allclose(precisions, [0.5, 0.5])
        np.testing.assert_allclose(recalls, [0.0, 1.0])

    def test_ap_includes_predictions_below_operating_confidence_cutoff(self):
        prediction = [np.array([[0.0, 0.0, 10.0, 10.0, 0.2]])]
        ground_truth = [np.array([[0.0, 0.0, 10.0, 10.0]])]

        report, _, _ = compute_metrics(
            prediction, ground_truth, confidence_threshold=0.5
        )

        self.assertEqual(report["true_positives"], 0)
        self.assertEqual(report["false_negatives"], 1)
        self.assertEqual(report["num_predicted_faces"], 0)
        self.assertEqual(report["num_detections_used_for_ap"], 1)
        self.assertAlmostEqual(report["AP50"], 1.0)


class DetectionLossTests(unittest.TestCase):
    def test_hard_negative_mining_only_backpropagates_selected_negatives(self):
        y_true = np.zeros((1, 1, 4, 5), dtype=np.float32)
        y_true[0, 0, 0, 0] = 1.0
        y_pred = np.zeros((1, 1, 4, 5), dtype=np.float32)
        y_pred[0, 0, :, 0] = [0.0, 4.0, -4.0, -1.0]
        y_pred[0, 0, :, 1:5] = 1.0
        variable = tf.Variable(y_pred)
        loss_fn = DetectionLoss(
            obj_weight=1.0, box_weight=1.0, neg_pos_ratio=1.0
        )

        with tf.GradientTape() as tape:
            loss = loss_fn(tf.constant(y_true), variable)
        gradients = tape.gradient(loss, variable).numpy()

        self.assertTrue(np.isfinite(float(loss)))
        self.assertNotEqual(float(gradients[0, 0, 1, 0]), 0.0)
        self.assertEqual(float(gradients[0, 0, 2, 0]), 0.0)
        self.assertEqual(float(gradients[0, 0, 3, 0]), 0.0)
        np.testing.assert_array_equal(gradients[0, 0, 1:, 1:5], 0.0)

    def test_zero_positive_cells_selects_a_negative_without_nan(self):
        y_true = tf.zeros((1, 1, 3, 5), dtype=tf.float32)
        variable = tf.Variable(
            [[[[ -3.0, 0, 0, 0, 0],
               [ -1.0, 0, 0, 0, 0],
               [ -2.0, 0, 0, 0, 0]]]],
            dtype=tf.float32,
        )
        loss_fn = DetectionLoss(
            obj_weight=1.0,
            box_weight=0.0,
            neg_pos_ratio=3.0,
            min_negatives=1,
        )

        with tf.GradientTape() as tape:
            loss = loss_fn(y_true, variable)
        gradients = tape.gradient(loss, variable).numpy()

        self.assertTrue(np.isfinite(float(loss)))
        self.assertNotEqual(float(gradients[0, 0, 1, 0]), 0.0)
        self.assertEqual(float(gradients[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(gradients[0, 0, 2, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
