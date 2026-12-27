import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from src.recognition_v2.arcface import ArcFaceHead
from src.recognition_v2.data import prepare_manifests, read_identity_annotations
from src.recognition_v2.inference import cosine_similarity
from src.recognition_v2.model import build_model
from src.recognition_v2.pipeline import load_manifest
from src.recognition_v2.train import epoch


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
            for split in ("train", "validation", "test"):
                with (root / "out" / f"{split}.csv").open() as stream:
                    identities.append({row["identity"] for row in csv.DictReader(stream)})
            self.assertFalse(identities[0] & identities[1] or identities[0] & identities[2] or identities[1] & identities[2])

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


if __name__ == "__main__":
    unittest.main()
