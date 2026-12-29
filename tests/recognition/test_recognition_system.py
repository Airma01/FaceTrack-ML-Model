import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import tensorflow as tf

from src.recognition.arcface import ArcFaceHead
from src.recognition.dataset import WebFaceRecordDataset
from src.recognition.detection_adapter import DetectionRecognitionPipeline, safe_face_crops
from src.recognition.evaluate import read_verification_bin
from src.recognition.inference import FaceRecognizer
from src.recognition.metrics import cosine_similarity
from src.recognition.metrics import verification_metrics
from src.recognition.model import build_model
from src.recognition.registration import IdentityRegistry
from src.recognition.train import _epoch, build_parser, train


def make_dataset(root, classes=4, per_class=2):
    rec_path = root / "train.rec"
    idx_path = root / "train.idx"
    lst_path = root / "train.lst"
    blobs, idx, rows = [], [], []
    offset = 0
    key = 0
    for label in range(classes):
        for sample in range(per_class):
            key += 1
            image = Image.new("RGB", (112, 112), ((label * 47 + sample * 9) % 255, label * 31 % 255, sample * 75 % 255))
            output = io.BytesIO()
            image.save(output, format="JPEG")
            payload = output.getvalue()
            blob = b"\x0a\x23\xd7\xce" + struct.pack("<I", 24 + len(payload)) + struct.pack("<IfQQ", 0, float(label), key, 0) + payload
            blob += b"\0" * ((-len(blob)) % 4)
            blobs.append(blob)
            idx.append(f"{key}\t{offset}\n")
            rows.append(f"0\t/test/{label}_{sample}.jpg\t{label}\t0\n")
            offset += len(blob)
    rec_path.write_bytes(b"".join(blobs))
    idx_path.write_text("".join(idx), encoding="ascii")
    lst_path.write_text("".join(rows), encoding="utf-8")


class RecognitionSystemTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        make_dataset(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_model_embedding_and_arcface_gradient(self):
        model = build_model(embedding_dim=512, width=0.125, blocks=(1, 1, 1, 1))
        embeddings = model(tf.random.uniform((2, 112, 112, 3), minval=-1, maxval=1), training=True)
        self.assertEqual(tuple(embeddings.shape), (2, 512))
        np.testing.assert_allclose(tf.norm(embeddings, axis=1).numpy(), np.ones(2), atol=1e-5)
        head = ArcFaceHead(num_classes=4, embedding_dim=512)
        with tf.GradientTape() as tape:
            tape.watch(embeddings)
            logits = head(embeddings, tf.constant([0, 1]))
            loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(tf.constant([0, 1]), logits, from_logits=True))
        gradients = tape.gradient(loss, [embeddings, head.kernel])
        self.assertEqual(tuple(logits.shape), (2, 4))
        self.assertTrue(all(g is not None and bool(tf.reduce_all(tf.math.is_finite(g))) for g in gradients))

    def test_float32_training_updates_all_connected_weights(self):
        model = build_model(embedding_dim=16, width=0.125, blocks=(1, 1, 1, 1))
        head = ArcFaceHead(num_classes=4, embedding_dim=16)
        head(model(tf.zeros((1, 112, 112, 3))), tf.constant([0]))
        optimizer = tf.keras.optimizers.SGD(learning_rate=1e-3)
        before = [v.numpy().copy() for v in model.trainable_variables + head.trainable_variables]
        data = [(tf.random.uniform((2, 112, 112, 3), -1, 1), tf.constant([0, 1]))]
        stats = _epoch(model, head, data, optimizer=optimizer)
        after = model.trainable_variables + head.trainable_variables
        self.assertEqual(stats["images"], 2)
        self.assertEqual(int(optimizer.iterations.numpy()), 1)
        self.assertTrue(any(not np.array_equal(old, variable.numpy()) for old, variable in zip(before, after)))

    def test_training_fails_on_disconnected_trainable_variable(self):
        class DisconnectedModel(tf.keras.Model):
            def __init__(self):
                super().__init__()
                self.projection = tf.keras.layers.Dense(16)
                self.unused = self.add_weight(shape=(), initializer="ones", trainable=True, name="unused")

            def call(self, inputs, training=False):
                return tf.math.l2_normalize(self.projection(inputs), axis=1)

        model = DisconnectedModel()
        head = ArcFaceHead(num_classes=4, embedding_dim=16)
        model(tf.zeros((1, 16)))
        head(tf.ones((1, 16)), tf.constant([0]))
        data = [(tf.ones((2, 16)), tf.constant([0, 1]))]
        with self.assertRaisesRegex(RuntimeError, "Disconnected trainable variables"):
            _epoch(model, head, data, optimizer=tf.keras.optimizers.SGD(1e-3))

    def test_legacy_loss_scaling_optimizer_api(self):
        class LegacyLossScaleOptimizer:
            def __init__(self):
                self.inner = tf.keras.optimizers.SGD(1e-3)
                self.scale = 128.0

            def get_scaled_loss(self, loss):
                return loss * self.scale

            def get_unscaled_gradients(self, gradients):
                return [gradient / self.scale for gradient in gradients]

            def apply_gradients(self, gradients):
                return self.inner.apply_gradients(gradients)

        model = build_model(embedding_dim=16, width=0.125, blocks=(1, 1, 1, 1))
        head = ArcFaceHead(num_classes=4, embedding_dim=16)
        head(model(tf.zeros((1, 112, 112, 3))), tf.constant([0]))
        optimizer = LegacyLossScaleOptimizer()
        stats = _epoch(model, head, [(tf.random.uniform((2, 112, 112, 3), -1, 1), tf.constant([0, 1]))], optimizer, mixed_precision=True)
        self.assertEqual(stats["images"], 2)
        self.assertEqual(int(optimizer.inner.iterations.numpy()), 1)

    def test_mixed_precision_training_when_gpu_supported(self):
        if not tf.config.list_physical_devices("GPU"):
            self.skipTest("No compatible GPU is available in this environment")
        previous = tf.keras.mixed_precision.global_policy()
        try:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            model = build_model(embedding_dim=16, width=0.125, blocks=(1, 1, 1, 1))
            head = ArcFaceHead(num_classes=4, embedding_dim=16)
            head(model(tf.zeros((1, 112, 112, 3))), tf.constant([0]))
            optimizer = tf.keras.mixed_precision.LossScaleOptimizer(tf.keras.optimizers.Adam(1e-3))
            data = [(tf.random.uniform((2, 112, 112, 3), -1, 1), tf.constant([0, 1]))]
            stats = _epoch(model, head, data, optimizer=optimizer, mixed_precision=True)
            self.assertEqual(stats["images"], 2)
            self.assertEqual(int(optimizer.iterations.numpy()), 1)
        finally:
            tf.keras.mixed_precision.set_global_policy(previous)

    def test_detection_box_crop_integration_and_small_box_rejection(self):
        frame = np.zeros((40, 50, 3), dtype=np.uint8)
        crops = safe_face_crops(frame, np.array([[-5, -5, 20, 20, 0.9], [20, 20, 2, 2, 0.8]]), min_face_size=10)
        self.assertEqual(len(crops), 1)
        np.testing.assert_array_equal(crops[0][0][:4], [0, 0, 15, 15])

        class StubRecognizer:
            def embed_array(self, images):
                self.shape = images.shape
                values = np.zeros((len(images), 512), dtype=np.float32)
                values[:, 0] = 1
                return values

        class StubRegistry:
            def identify_embedding(self, embedding):
                return {"identity": "person-a", "known": True, "similarity": 0.99, "threshold": 0.8}

        pipeline = DetectionRecognitionPipeline(object(), StubRecognizer(), StubRegistry(), min_face_size=10)
        with patch("src.recognition.detection_adapter.detect_image", return_value=np.array([[-5, -5, 20, 20, 0.9], [20, 20, 2, 2, 0.8]], dtype=np.float32)):
            result = pipeline.recognize_bgr(frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["identity"], "person-a")
        self.assertEqual(result[0]["crop_method"], "bounding_box_resize_no_landmark_alignment")

    def test_bin_reader_and_cosine(self):
        image = Image.new("RGB", (112, 112), (20, 40, 60))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
        encoded = buffer.getvalue()
        path = self.root / "toy.bin"
        path.write_bytes(struct.pack("<ii", 112, 112) + struct.pack("<i", len(encoded)) + encoded + struct.pack("<i", len(encoded)) + encoded + b"\1")
        pairs, same, dims = read_verification_bin(path)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(dims, (112, 112))
        self.assertEqual(same.tolist(), [True])
        self.assertAlmostEqual(float(cosine_similarity(np.array([1, 0]), np.array([1, 0]))), 1.0)

    def test_verification_metrics_and_cross_validated_threshold(self):
        scores = np.array([0.8, 0.8, 0.8, 0.8, -0.8, -0.8, -0.8, -0.8], dtype=np.float32)
        same = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
        report = verification_metrics(scores, same, folds=4)
        self.assertEqual(report["accuracy_mean"], 1.0)
        self.assertEqual(report["num_pairs"], 8)
        self.assertEqual(report["tar_at_far"]["0.01"], 1.0)
        self.assertEqual(report["eer"], 0.0)

    def test_small_training_checkpoint_inference_registration(self):
        args = build_parser().parse_args([
            "--dataset", str(self.root), "--epochs", "1", "--batch-size", "4",
            "--embedding-dim", "512", "--backbone", "legacy", "--width", "0.125", "--workers", "1",
            "--device", "cpu", "--validation-fraction", "0.5",
            "--checkpoint-dir", str(self.root / "checkpoints"), "--run-name", "tiny-smoke",
        ])
        run_dir = train(args)
        self.assertTrue(tf.train.latest_checkpoint(str(run_dir / "latest")))
        best = tf.train.latest_checkpoint(str(run_dir / "best"))
        self.assertTrue(best)
        model = FaceRecognizer(best, embedding_dim=512, width=0.125)
        face_path = self.root / "face.jpg"
        Image.new("RGB", (112, 112), (200, 100, 30)).save(face_path)
        embedding = model.embed_path(face_path)
        self.assertEqual(embedding.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0, places=5)
        comparison = model.compare(face_path, face_path, threshold=0.99)
        self.assertTrue(comparison["match"])
        database = IdentityRegistry(model, self.root / "registry.json", threshold=0.95)
        vector = np.zeros(512, dtype=np.float32)
        vector[0] = 1
        database.register_embedding("person-a", vector)
        self.assertTrue(database.identify_embedding(vector)["known"])
        unknown = np.zeros(512, dtype=np.float32)
        unknown[1] = 1
        self.assertFalse(database.identify_embedding(unknown)["known"])
        self.assertTrue(json.loads((self.root / "registry.json").read_text())["identities"]["person-a"])
        reopened = IdentityRegistry(model, self.root / "registry.json", threshold=0.95)
        self.assertTrue(reopened.identify_embedding(vector)["known"])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            reopened.register_embedding("person-b", np.ones(3, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            reopened.register_embedding("person-b", np.full(512, np.nan, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "identity name"):
            reopened.register_embedding("bad\nname", np.ones(512, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "already registered"):
            reopened.register_embedding("person-a", vector)


if __name__ == "__main__":
    unittest.main()
