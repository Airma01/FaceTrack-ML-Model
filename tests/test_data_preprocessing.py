import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import config
from src.data.dataset_loader import FaceDetectionDataset
from src.preprocessing.annotation_parser import BoundingBox
from src.preprocessing.image_preprocessor import letterbox_image, resize_with_boxes


class BoundingBoxPreprocessingTests(unittest.TestCase):
    def test_letterbox_preserves_aspect_ratio_and_detector_metadata(self):
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        boxed, meta = letterbox_image(image, 320)
        self.assertEqual(boxed.shape, (320, 320, 3))
        self.assertEqual(meta["orig_w"], 80)
        self.assertEqual(meta["orig_h"], 40)
        self.assertAlmostEqual(meta["scale"], 4.0)
        self.assertEqual(meta["pad_left"], 0)
        self.assertEqual(meta["pad_top"], 80)

    def test_resize_applies_expected_independent_coordinate_scales(self):
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        box = BoundingBox(x=10, y=5, w=20, h=10)

        resized, boxes = resize_with_boxes(image, [box], target_size=320)

        self.assertEqual(resized.shape, (320, 320, 3))
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(boxes[0].to_list(), [40, 40, 80, 80])

    def test_resize_preserves_multiple_valid_boxes(self):
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        boxes = [
            BoundingBox(x=10, y=5, w=20, h=10),
            BoundingBox(x=40, y=20, w=10, h=10),
        ]

        _, resized_boxes = resize_with_boxes(image, boxes, target_size=320)

        self.assertEqual(len(resized_boxes), 2)
        np.testing.assert_allclose(
            [box.to_list() for box in resized_boxes],
            [[40, 40, 80, 80], [160, 160, 40, 80]],
        )

    def test_invalid_and_non_finite_boxes_are_excluded(self):
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        boxes = [
            BoundingBox(x=10, y=5, w=20, h=10),
            BoundingBox(x=10, y=5, w=20, h=10, invalid=1),
            BoundingBox(x=10, y=5, w=0, h=10),
            BoundingBox(x=float("nan"), y=5, w=20, h=10),
            BoundingBox(x=100, y=5, w=20, h=10),
        ]

        _, resized_boxes = resize_with_boxes(image, boxes, target_size=320)

        self.assertEqual(len(resized_boxes), 1)
        np.testing.assert_allclose(resized_boxes[0].to_list(), [40, 40, 80, 80])

    def test_prepared_boxes_are_not_rescaled_from_original_image_dimensions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image = np.zeros((40, 80, 3), dtype=np.uint8)
            image_path = root / "face.jpg"
            self.assertTrue(cv2.imwrite(str(image_path), image))
            annotation_path = root / "annotations.json"
            annotation_path.write_text(
                json.dumps([{
                    "image_path": "face.jpg",
                    "original_width": 80,
                    "original_height": 40,
                    "target_size": config.INPUT_SIZE,
                    "num_faces": 2,
                    "boxes": [
                        [40, 40, 80, 80],
                        [160, 160, 40, 80],
                    ],
                }]),
                encoding="utf-8",
            )
            dataset = FaceDetectionDataset(annotation_path, root)

            loaded_image, targets = dataset._load_and_preprocess(0)

            self.assertEqual(
                loaded_image.shape,
                (config.INPUT_SIZE, config.INPUT_SIZE, 3),
            )
            self.assertEqual(int(targets[:, 0].sum()), 2)
            np.testing.assert_allclose(
                targets[:2, 1:5],
                [[40, 40, 80, 80], [160, 160, 40, 80]],
            )
            self.assertTrue(
                np.all(targets[:2, 1] + targets[:2, 3] <= config.INPUT_SIZE)
            )
            self.assertTrue(
                np.all(targets[:2, 2] + targets[:2, 4] <= config.INPUT_SIZE)
            )
            self.assertTrue(np.all(targets[:2, 3:5] > 0))

    def test_repeated_dataset_preprocessing_does_not_rescale_boxes_again(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "face.jpg"
            self.assertTrue(
                cv2.imwrite(
                    str(image_path), np.zeros((40, 80, 3), dtype=np.uint8)
                )
            )
            annotation_path = root / "annotations.json"
            annotation_path.write_text(
                json.dumps([{
                    "image_path": "face.jpg",
                    "original_width": 80,
                    "original_height": 40,
                    "target_size": config.INPUT_SIZE,
                    "boxes": [[40, 40, 80, 80]],
                }]),
                encoding="utf-8",
            )
            dataset = FaceDetectionDataset(annotation_path, root)

            _, first_targets = dataset._load_and_preprocess(0)
            _, second_targets = dataset._load_and_preprocess(0)

            np.testing.assert_array_equal(first_targets, second_targets)
            np.testing.assert_allclose(first_targets[0, 1:5], [40, 40, 80, 80])

    def test_image_metadata_mismatch_is_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.assertTrue(
                cv2.imwrite(
                    str(root / "face.jpg"), np.zeros((40, 80, 3), dtype=np.uint8)
                )
            )
            annotation_path = root / "annotations.json"
            annotation_path.write_text(
                json.dumps([{
                    "image_path": "face.jpg",
                    "original_width": 81,
                    "original_height": 40,
                    "target_size": config.INPUT_SIZE,
                    "boxes": [[40, 40, 80, 80]],
                }]),
                encoding="utf-8",
            )
            dataset = FaceDetectionDataset(annotation_path, root)

            with self.assertRaisesRegex(ValueError, "annotations record"):
                dataset._load_and_preprocess(0)


if __name__ == "__main__":
    unittest.main()
