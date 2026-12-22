import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from src.evaluation.metrics import evaluate_size_bucket
from src.preprocessing.annotation_parser import parse_aflw_annotation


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


if __name__ == "__main__":
    unittest.main()
