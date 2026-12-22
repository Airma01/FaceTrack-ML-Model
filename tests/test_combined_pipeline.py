import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from src.data.dataset_loader import FaceDetectionDataset
from src.evaluation.evaluate import check_evaluation_request
from src.evaluation.metrics import evaluate_size_bucket
from src.preprocessing.annotation_parser import parse_aflw_annotation
from src.preprocessing.prepare_dataset import check_no_leakage


class AFLWParserTests(unittest.TestCase):
    def parse(self, content, margins=(0, 0, 0, 0)):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.mat"
            savemat(str(path), content)
            return parse_aflw_annotation(path, 450, 450, margins)

    def test_pt3d_68_uses_x_y_and_ignores_depth(self):
        pts = np.zeros((3, 68))
        pts[0] = np.linspace(100, 300, 68)
        pts[1] = np.linspace(150, 350, 68)
        pts[2] = 9999
        box, key = self.parse({"pt3d_68": pts}, margins=(0, 0.2, 0, 0))
        self.assertEqual(key, "pt3d_68")
        np.testing.assert_allclose(box.to_list(), [100, 110, 200, 240])

    def test_pt2d_fallback_skips_invisible_points(self):
        pts = -np.ones((2, 21))
        pts[:, :6] = [[100, 120, 140, 160, 180, 200], [110, 130, 150, 170, 190, 210]]
        box, key = self.parse({"pt2d": pts})
        self.assertEqual(key, "pt2d")
        np.testing.assert_allclose(box.to_list(), [100, 110, 100, 100])

    def test_bad_annotations_are_rejected_with_a_reason(self):
        for content in (
            {"Illum_Para": np.zeros((1, 10))},
            {"pt2d": -np.ones((2, 21))},
            {"pt3d_68": np.full((3, 68), np.nan)},
            {"pt3d_68": np.full((3, 68), 5000.0)},
        ):
            box, reason = self.parse(content)
            self.assertIsNone(box)
            self.assertTrue(reason)


class SizeBucketTests(unittest.TestCase):
    def test_faces_outside_the_bucket_are_ignored_not_penalised(self):
        gts = [np.array([[0, 0, 10, 10], [100, 100, 100, 100]], dtype=float)]
        preds = [np.array([[100, 100, 100, 100, 0.9], [0, 0, 10, 10, 0.8]])]
        row = evaluate_size_bucket(preds, gts, 0, 32, confidence_threshold=0.5)
        self.assertEqual(row["faces"], 1)
        self.assertAlmostEqual(row["AP50"], 1.0)
        self.assertAlmostEqual(row["recall"], 1.0)


class SamplingAndSplitTests(unittest.TestCase):
    def dataset(self, sampling):
        samples = [{"image_path": f"w{i}", "source": "WIDER_FACE", "boxes": []} for i in range(20)]
        samples += [{"image_path": f"a{i}", "source": "AFLW2000", "boxes": []} for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.json"
            path.write_text(json.dumps(samples))
            return FaceDetectionDataset(path, Path(tmp), training=True,
                                        sampling=sampling, aflw_weight=0.2)

    def test_epoch_share_per_strategy(self):
        for sampling, expected in (("natural", 10), ("balanced", 15), ("weighted", 6)):
            order = self.dataset(sampling).epoch_indices(1)
            self.assertEqual(len(order), 30)
            self.assertEqual(int((order >= 20).sum()), expected, sampling)

    def test_order_is_reproducible_and_changes_each_epoch(self):
        data = self.dataset("natural")
        np.testing.assert_array_equal(data.epoch_indices(1), data.epoch_indices(1))
        self.assertFalse(np.array_equal(data.epoch_indices(1), data.epoch_indices(2)))

    def test_validation_image_in_training_is_rejected(self):
        row = {"image_path": "a.jpg", "source": "AFLW2000"}
        with self.assertRaisesRegex(ValueError, "found in training"):
            check_no_leakage([row], [row])


class EvaluationRequestTests(unittest.TestCase):
    def test_combined_validation_needs_an_explicit_model(self):
        with self.assertRaisesRegex(ValueError, "needs --model"):
            check_evaluation_request(None, "val_wider")

    def test_missing_checkpoint_is_not_silently_replaced(self):
        with self.assertRaises(FileNotFoundError):
            check_evaluation_request(Path("no/such.keras"), "val_aflw")


if __name__ == "__main__":
    unittest.main()
