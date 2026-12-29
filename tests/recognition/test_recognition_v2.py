import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from src.recognition_v2.arcface import ArcFaceHead
from src.recognition_v2.data import prepare_manifests, read_identity_annotations
from src.recognition_v2.inference import FaceRecognizerV2, cosine_similarity
from src.recognition_v2.model import build_model
from src.recognition_v2.pipeline import load_manifest, validate_split_manifests
from src.recognition_v2.train import (
    build_parser,
    calibrate_verification_threshold,
    epoch,
    sample_validation_pairs,
    train,
)


class RecognitionV2Tests(unittest.TestCase):
    def test_identity_parser(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "identity_CelebA.txt"
            path.write_text("000001.jpg 1\n000002.jpg 14\n")
            self.assertEqual(read_identity_annotations(path), [("000001.jpg", "1"), ("000002.jpg", "14")])
            path.write_text("000001.jpg 1\n000001.jpg 2\n")
            with self.assertRaises(ValueError):
                read_identity_annotations(path)
            with self.assertRaises(ValueError):
                read_identity_annotations(path, allow_duplicate_records=True)
            path.write_text("000001.jpg 1\n000001.jpg 1\n")
            self.assertEqual(len(read_identity_annotations(path, allow_duplicate_records=True)), 2)

    def test_prepare_manifests_disjoint_and_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            images.mkdir()
            annotations = []
            for identity in range(1, 7):
                for sample in range(10):
                    name = f"{identity:02}_{sample:02}.jpg"
                    Image.new("RGB", (20, 18), (identity * 20, sample, 90)).save(images / name)
                    annotations.append(f"{name} {identity}\n")
            annotations.append("01_00.jpg 1\n")
            identity_file = root / "identity_CelebA.txt"
            identity_file.write_text("".join(annotations))
            report = prepare_manifests(images, identity_file, root / "out", target_images=30, seed=8)
            self.assertEqual(sum(report["selected"].values()), 30)
            self.assertEqual(report["duplicate_records"], 1)
            identities = []
            labels_by_split = []
            for split in ("train", "validation", "test"):
                with (root / "out" / f"{split}.csv").open() as stream:
                    records = list(csv.DictReader(stream))
                    identities.append({row["identity"] for row in records})
                    labels_by_split.append({row["identity"]: int(row["label"]) for row in records})
                    self.assertTrue(all(row["label"] != "" for row in records))
            self.assertFalse(identities[0] & identities[1] or identities[0] & identities[2] or identities[1] & identities[2])
            self.assertGreaterEqual(len(identities[1]), 2)
            validate_split_manifests(*(root / "out" / f"{split}.csv" for split in ("train", "validation", "test")))
            for mapping in labels_by_split:
                self.assertEqual(set(mapping.values()), set(range(len(mapping))))

    def test_prepare_manifests_resolves_nested_image_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_root = root / "outer" / "img_align_celeba" / "img_align_celeba"
            image_root.mkdir(parents=True)
            annotations = []
            for identity in range(1, 7):
                for sample in range(10):
                    name = f"{identity:02}_{sample:02}.jpg"
                    Image.new("RGB", (20, 18), (identity * 20, sample, 90)).save(image_root / name)
                    annotations.append(f"{name} {identity}\n")
            identity_file = root / "identity_CelebA.txt"
            identity_file.write_text("".join(annotations))

            report = prepare_manifests(
                root / "outer", identity_file, root / "out", target_images=30, seed=19
            )

            self.assertEqual(report["image_root"], str(image_root))
            self.assertEqual(sum(report["selected"].values()), 30)
            validate_split_manifests(
                *(root / "out" / f"{split}.csv" for split in ("train", "validation", "test"))
            )

    def test_manifest_rejects_identity_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "train.csv", root / "validation.csv"
            first.write_text("image,identity,label\na.jpg,person-a,0\n")
            second.write_text("image,identity,label\nb.jpg,person-a,0\n")
            with self.assertRaisesRegex(ValueError, "Identity leakage"):
                validate_split_manifests(first, second)

    def test_validation_pairs_are_reproducible_balanced_and_calibratable(self):
        embeddings = np.asarray([[1, 0], [.99, .1], [.8, .6], [0, 1], [.1, .99], [.6, .8]], dtype=np.float32)
        labels = np.asarray([0, 0, 0, 1, 1, 1])
        similarities_a, same_a = sample_validation_pairs(embeddings, labels, seed=17, pairs_per_identity=2)
        similarities_b, same_b = sample_validation_pairs(embeddings, labels, seed=17, pairs_per_identity=2)
        np.testing.assert_array_equal(similarities_a, similarities_b)
        np.testing.assert_array_equal(same_a, same_b)
        self.assertEqual(int(same_a.sum()), int((~same_a).sum()))
        calibrated = calibrate_verification_threshold(similarities_a, same_a)
        self.assertGreaterEqual(calibrated["balanced_accuracy"], 0.5)
        self.assertGreaterEqual(calibrated["threshold"], -1.0)
        self.assertLessEqual(calibrated["threshold"], 1.0)

    def test_dataset_model_arcface_gradient_and_normalization(self):
        model = build_model(embedding_dim=512, width=0.125)
        sample = tf.random.uniform((2, 112, 112, 3))
        embeddings = model(sample, training=False)
        self.assertEqual(tuple(embeddings.shape), (2, 512))
        np.testing.assert_allclose(tf.norm(embeddings, axis=1).numpy(), [1, 1], atol=1e-5)
        head = ArcFaceHead(3, 512)
        with tf.GradientTape() as tape:
            train_embeddings = model(sample, training=True)
            loss = head.loss(train_embeddings, tf.constant([0, 2]))
        self.assertTrue(np.isfinite(loss.numpy()))
        self.assertTrue(all(g is not None for g in tape.gradient(loss, model.trainable_variables + head.trainable_variables)))

    def test_pipeline_and_cosine(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (14, 19), (20, 50, 70)).save(root / "face.jpg")
            manifest = root / "train.csv"
            manifest.write_text("image,identity,label\nface.jpg,77,0\n")
            images, labels = next(iter(load_manifest(manifest, root, batch_size=1)))
            self.assertEqual(tuple(images.shape), (1, 112, 112, 3))
            self.assertEqual(labels.numpy().tolist(), [0])
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)

    def test_training_step_and_checkpoint_round_trip(self):
        model = build_model(embedding_dim=8, width=0.125)
        head = ArcFaceHead(2, 8)
        head(model(tf.zeros((1, 112, 112, 3))), tf.constant([0]))
        optimizer = tf.keras.optimizers.AdamW(1e-4)
        stats = epoch(model, head, [(tf.random.uniform((2, 112, 112, 3)), tf.constant([0, 1]))], optimizer)
        self.assertEqual(stats["images"], 2)
        self.assertEqual(int(optimizer.iterations.numpy()), 1)
        sample = tf.random.uniform((1, 112, 112, 3))
        expected = model(sample, training=False).numpy()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = tf.train.Checkpoint(model=model, head=head)
            prefix = checkpoint.save(str(Path(directory) / "v2"))
            restored_model = build_model(embedding_dim=8, width=0.125)
            restored_head = ArcFaceHead(2, 8)
            restored_head(restored_model(tf.zeros((1, 112, 112, 3))), tf.constant([0]))
            tf.train.Checkpoint(model=restored_model, head=restored_head).restore(prefix).expect_partial()
            np.testing.assert_allclose(restored_model(sample, training=False).numpy(), expected, atol=1e-6)

    def test_training_resume_restores_epoch_and_optimizer_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            images.mkdir()
            annotations = []
            for identity in range(1, 8):
                for sample in range(8):
                    name = f"{identity:02}_{sample:02}.jpg"
                    Image.new("RGB", (112, 112), (identity * 30, sample * 20, 80)).save(images / name)
                    annotations.append(f"{name} {identity}\n")
            annotation_file = root / "identity_CelebA.txt"
            annotation_file.write_text("".join(annotations))
            prepare_manifests(
                images,
                annotation_file,
                root / "manifests",
                target_images=40,
                seed=31,
                validation_fraction=0.2,
                test_fraction=0.3,
            )
            base = [
                "--train-manifest", str(root / "manifests/train.csv"),
                "--validation-manifest", str(root / "manifests/validation.csv"),
                "--test-manifest", str(root / "manifests/test.csv"),
                "--image-root", str(images), "--output", str(root / "checkpoints"),
                "--run-name", "resume-test", "--batch-size", "4", "--max-train-samples", "4",
                "--embedding-dim", "8", "--width", "0.125", "--seed", "31",
            ]
            train(build_parser().parse_args(base + ["--epochs", "1"]))
            train(build_parser().parse_args(base + ["--epochs", "2", "--resume"]))
            history = json.loads((root / "checkpoints/resume-test/history.json").read_text())
            self.assertEqual([row["epoch"] for row in history], [1, 2])
            self.assertTrue((root / "checkpoints/resume-test/latest/ckpt-2.index").is_file())
            export_path = root / "checkpoints/resume-test/face_embedding.keras"
            self.assertTrue(export_path.is_file())
            recognizer = FaceRecognizerV2(export_path)
            sample_image = tf.zeros((1, 112, 112, 3))
            self.assertEqual(recognizer.embed(sample_image).shape, (1, 8))
            self.assertTrue((root / "checkpoints/resume-test/validation_results.json").is_file())
            self.assertTrue((root / "checkpoints/resume-test/test_results.json").is_file())


if __name__ == "__main__":
    unittest.main()
