import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from scipy.io import savemat

import config
from src.data.dataset_loader import FaceDetectionDataset
from src.evaluation.evaluate import check_evaluation_request
from src.evaluation.metrics import evaluate_size_bucket
from src.preprocessing.annotation_parser import box_from_landmarks, parse_aflw_annotation
from src.preprocessing.prepare_dataset import check_no_leakage, prepare_combined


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

    def test_landmark_box_applies_top_margin_then_clips_to_image(self):
        points = np.array([[5, 2], [50, 30]], dtype=np.float64)

        box = box_from_landmarks(
            points, 60, 40, margins=(0.0, 0.2, 0.0, 0.0)
        )

        assert box is not None
        np.testing.assert_allclose(box.to_list(), [5, 0, 45, 30])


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

    def test_duplicate_training_image_is_rejected(self):
        row = {"image_path": "a.jpg", "source": "WIDER_FACE"}
        with self.assertRaisesRegex(ValueError, "Duplicate image path in training"):
            check_no_leakage([row, row])

    def test_duplicate_validation_image_is_rejected(self):
        row = {"image_path": "a.jpg", "source": "AFLW2000"}
        with self.assertRaisesRegex(ValueError, "Duplicate image path in validation"):
            check_no_leakage([], [row, row])

    def test_same_relative_path_from_different_sources_is_not_a_duplicate(self):
        train = [{"image_path": "face.jpg", "source": "WIDER_FACE"}]
        val = [{"image_path": "face.jpg", "source": "AFLW2000"}]
        check_no_leakage(train, val)


class CombinedPreparationTests(unittest.TestCase):
    def _write_image(self, path, color):
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((40, 80, 3), color, dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(path), image))

    def test_combined_preparation_labels_sources_scales_boxes_and_batches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            wider_train = root / "wider_train"
            wider_val = root / "wider_val"
            aflw_root = root / "aflw"
            train_annot = root / "wider_train.txt"
            val_annot = root / "wider_val.txt"
            combined_root = root / "processed" / "combined"

            def create_wider_split(images_root, annotation_path, split):
                lines = []
                for index in range(2):
                    relative = Path("person") / f"{split}_{index}.jpg"
                    self._write_image(images_root / relative, 20 + index)
                    lines.extend([relative.as_posix(), "1", "10 5 20 10 0 0 0 0 0 0"])
                annotation_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            create_wider_split(wider_train, train_annot, "train")
            create_wider_split(wider_val, val_annot, "val")

            points = np.zeros((3, 68))
            points[0] = np.linspace(10, 50, 68)
            points[1] = np.linspace(10, 30, 68)
            points[2] = 1000
            for index in range(3):
                image_path = aflw_root / f"face_{index}.jpg"
                self._write_image(image_path, 40 + index)
                savemat(str(aflw_root / f"face_{index}.mat"), {"pt3d_68": points})
            self._write_image(aflw_root / "unmatched.jpg", 80)
            self._write_image(aflw_root / "invalid.jpg", 90)
            savemat(str(aflw_root / "invalid.mat"), {"other": np.zeros((1, 2))})

            overrides = {
                "WIDER_TRAIN_IMAGES": wider_train,
                "WIDER_VAL_IMAGES": wider_val,
                "WIDER_TRAIN_ANNOT": train_annot,
                "WIDER_VAL_ANNOT": val_annot,
                "AFLW_ROOT": aflw_root,
                "COMBINED_DATASET_ROOT": combined_root,
                "COMBINED_TRAIN_JSON": combined_root / "train_annotations.json",
                "COMBINED_VAL_WIDER_JSON": combined_root / "val_wider_annotations.json",
                "COMBINED_VAL_AFLW_JSON": combined_root / "val_aflw_annotations.json",
                "COMBINED_STATS_JSON": combined_root / "preparation_stats.json",
                "COMBINED_WIDER_TRAIN_SUBSET": None,
                "COMBINED_WIDER_VAL_SUBSET": None,
                "AFLW_VAL_FRACTION": 0.2,
                "AFLW_BOX_MARGINS": (0.0, 0.2, 0.0, 0.0),
            }
            with patch.multiple(config, **overrides):
                stats = prepare_combined()

                with open(config.COMBINED_TRAIN_JSON, encoding="utf-8") as file:
                    train = json.load(file)
                with open(config.COMBINED_VAL_WIDER_JSON, encoding="utf-8") as file:
                    val_wider = json.load(file)
                with open(config.COMBINED_VAL_AFLW_JSON, encoding="utf-8") as file:
                    val_aflw = json.load(file)

                self.assertEqual(
                    {sample["source"] for sample in train},
                    {"WIDER_FACE", "AFLW2000"},
                )
                self.assertTrue(all(s["source"] == "WIDER_FACE" for s in val_wider))
                self.assertTrue(all(s["source"] == "AFLW2000" for s in val_aflw))
                self.assertEqual(stats["counts"]["combined_train"], len(train))
                self.assertIn("invalid.mat", stats["aflw2000"]["invalid_annotations"])
                self.assertIn(
                    "unmatched.jpg",
                    stats["aflw2000"]["missing_pairs"]["images_without_mat"],
                )
                self.assertIn("WIDER_FACE", stats["train"])
                self.assertIn("AFLW2000", stats["train"])

                wider_sample = next(s for s in train if s["source"] == "WIDER_FACE")
                aflw_sample = next(s for s in train if s["source"] == "AFLW2000")
                np.testing.assert_allclose(wider_sample["boxes"][0], [40, 40, 80, 80])
                np.testing.assert_allclose(aflw_sample["boxes"][0], [40, 48, 160, 192])

                dataset = FaceDetectionDataset(
                    config.COMBINED_TRAIN_JSON,
                    root,
                    source_roots={
                        "WIDER_FACE": wider_train,
                        "AFLW2000": aflw_root,
                    },
                )
                images, targets = next(iter(
                    dataset.build(batch_size=2, shuffle=False, augment=False)
                ))
                self.assertEqual(tuple(images.shape), (2, config.INPUT_SIZE, config.INPUT_SIZE, 3))
                self.assertEqual(tuple(targets.shape), (2, dataset.max_faces_per_image, 5))
                self.assertTrue(np.all(targets.numpy()[:, 0, 0] == 1))


class EvaluationRequestTests(unittest.TestCase):
    def test_combined_validation_needs_an_explicit_model(self):
        with self.assertRaisesRegex(ValueError, "needs --model"):
            check_evaluation_request(None, "val_wider")

    def test_missing_checkpoint_is_not_silently_replaced(self):
        with self.assertRaises(FileNotFoundError):
            check_evaluation_request(Path("no/such.keras"), "val_aflw")


if __name__ == "__main__":
    unittest.main()
