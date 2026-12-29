import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.preprocessing.face_alignment import ARCFACE_112_TEMPLATE, align_face, estimate_similarity_transform
from src.preprocessing.retinaface_detector import FaceDetection, RetinaFaceDetector
from src.integration.face_pipeline import RetinaFaceRecognitionPipeline
from src.recognition.losses.arcface import ArcFaceHead
from src.recognition.inference import FaceRecognizer
from src.recognition.models.embedding_model import build_embedding_model
from src.recognition.registration import IdentityRegistry


class IResNetAlignmentTests(unittest.TestCase):
    def test_bottleneck_iresnet50_shape_normalization_and_configuration(self):
        model = build_embedding_model()
        result = model(tf.random.uniform((1, 112, 112, 3), -1, 1), training=False)
        self.assertEqual(tuple(result.shape), (1, 512))
        self.assertAlmostEqual(float(tf.norm(result[0]).numpy()), 1.0, places=5)
        self.assertEqual(model.blocks, (3, 4, 14, 3))
        self.assertEqual(sum(model.blocks), 24)
        self.assertGreater(model.count_params(), 20_000_000)

    def test_arcface_forward_and_embedding_gradient(self):
        embeddings = tf.Variable(tf.math.l2_normalize(tf.random.normal((3, 512)), axis=1))
        head = ArcFaceHead(num_classes=7, embedding_dim=512, margin=0.5, scale=64.0)
        labels = tf.constant([0, 3, 6], dtype=tf.int32)
        with tf.GradientTape() as tape:
            logits = head(embeddings, labels)
            loss = head.loss(embeddings, labels)
        embedding_gradient, weights_gradient = tape.gradient(loss, [embeddings, head.kernel])
        self.assertEqual(tuple(logits.shape), (3, 7))
        self.assertTrue(bool(tf.reduce_all(tf.math.is_finite(logits))))
        self.assertIsNotNone(embedding_gradient)
        self.assertIsNotNone(weights_gradient)
        self.assertGreater(float(tf.norm(embedding_gradient).numpy()), 0.0)

    def test_iresnet_keras_round_trip(self):
        model = build_embedding_model()
        sample = tf.random.uniform((1, 112, 112, 3), -1, 1)
        expected = model(sample, training=False).numpy()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "embedding.keras"
            model.save(path)
            restored = tf.keras.models.load_model(path)
            actual = restored(sample, training=False).numpy()
            recognizer = FaceRecognizer(path)
            inference_vector = recognizer.embed_array(sample.numpy())[0]
            registry = IdentityRegistry(recognizer, Path(root) / "faces.json")
            registry.register_embedding("test-person", inference_vector)
            self.assertTrue(registry.identify_embedding(inference_vector)["known"])
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(inference_vector, expected[0], atol=1e-5, rtol=1e-5)

    def test_similarity_alignment_maps_synthetic_landmarks(self):
        source_points = ARCFACE_112_TEMPLATE * 1.4 + np.asarray([34.0, 19.0], np.float32)
        transform = estimate_similarity_transform(source_points)
        mapped = source_points @ transform[:, :2].T + transform[:, 2]
        np.testing.assert_allclose(mapped, ARCFACE_112_TEMPLATE, atol=1e-4)
        image = np.zeros((210, 210, 3), dtype=np.uint8)
        aligned = align_face(image, source_points)
        self.assertEqual(aligned.shape, (112, 112, 3))
        self.assertEqual(aligned.dtype, np.uint8)

    def test_alignment_rejects_invalid_landmarks(self):
        image = np.zeros((112, 112, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            align_face(image, np.zeros((4, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            align_face(image, np.full((5, 2), np.nan, dtype=np.float32))

    def test_retinaface_backend_contract_and_invalid_results(self):
        class FakeBackend:
            def detect(self, image_rgb):
                points = ARCFACE_112_TEMPLATE.copy()
                return [
                    FaceDetection(np.asarray([-3, 2, 80, 90]), points, 0.9),
                    FaceDetection(np.asarray([1, 2, 3, 4]), points, 0.1),
                    FaceDetection(np.asarray([np.nan, 2, 5, 6]), points, 0.99),
                ]

        detector = RetinaFaceDetector(FakeBackend(), confidence_threshold=0.5)
        faces = detector.detect(np.zeros((100, 100, 3), np.uint8))
        self.assertEqual(len(faces), 1)
        np.testing.assert_array_equal(faces[0].box, [0, 2, 80, 90])
        self.assertEqual(faces[0].landmarks.shape, (5, 2))
        self.assertEqual(len(detector.detect(np.zeros((100, 100, 3), np.uint8))), 1)
        with self.assertRaises(ValueError):
            detector.detect(np.zeros((100, 100), np.uint8))

    def test_landmark_pipeline_aligns_faces_before_embedding(self):
        points = ARCFACE_112_TEMPLATE * 0.8 + np.asarray([25.0, 15.0], np.float32)

        class FakeDetector:
            def detect(self, image_rgb):
                return [FaceDetection(np.asarray([10, 10, 100, 100]), points, 0.95)]

        class FakeRecognizer:
            def embed_array(self, batch):
                self.input_shape = batch.shape
                vectors = np.zeros((len(batch), 512), dtype=np.float32)
                vectors[:, 0] = 1.0
                return vectors

        class FakeRegistry:
            def identify_embedding(self, embedding):
                return {"identity": "alice", "known": True, "similarity": 0.99, "threshold": 0.8}

        recognizer = FakeRecognizer()
        pipeline = RetinaFaceRecognitionPipeline(FakeDetector(), recognizer, FakeRegistry())
        image = np.full((160, 160, 3), 120, dtype=np.uint8)
        result = pipeline.recognize_rgb(image)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["identity"], "alice")
        self.assertEqual(result[0]["alignment"], "five_point_similarity_112")
        self.assertEqual(recognizer.input_shape, (1, 112, 112, 3))

    def test_pytorch_weight_load_requires_verified_weight_license(self):
        with self.assertRaisesRegex(ValueError, "verified license"):
            RetinaFaceDetector.from_pytorch_checkpoint("missing-repo", "missing-weights.pth")

    def test_legacy_pickle_requires_hash_and_hash_is_checked_before_loading(self):
        import hashlib

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            repo = root / "retinaface"
            (repo / "models").mkdir(parents=True)
            (repo / "models" / "retinaface.py").write_text("# fixture")
            checkpoint = root / "weights.pth"
            checkpoint.write_bytes(b"synthetic legacy checkpoint bytes")
            arguments = {
                "repository_root": repo,
                "checkpoint_path": checkpoint,
                "weights_license_verified": True,
                "weights_license_reference": "synthetic test fixture",
                "network": "mobile0.25",
                "allow_legacy_pickle": True,
            }
            with self.assertRaisesRegex(ValueError, "requires an expected SHA-256"):
                RetinaFaceDetector.from_pytorch_checkpoint(**arguments)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                RetinaFaceDetector.from_pytorch_checkpoint(**arguments, expected_sha256="0" * 64)
            correct_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            self.assertEqual(len(correct_digest), 64)


if __name__ == "__main__":
    unittest.main()
