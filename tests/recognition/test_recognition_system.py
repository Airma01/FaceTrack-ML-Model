import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from src.recognition.arcface import ArcFaceHead
from src.recognition.dataset import WebFaceRecordDataset
from src.recognition.evaluate import read_verification_bin
from src.recognition.inference import FaceRecognizer
from src.recognition.metrics import cosine_similarity
from src.recognition.model import build_model
from src.recognition.registration import IdentityRegistry
from src.recognition.train import build_parser, train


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
            blob = b"\x0a\x23\xd7\xce" + struct.pack("<IfQQ", len(payload) + 16, 0.0, key << 32, 0) + b"\0" * 4 + payload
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

    def test_small_training_checkpoint_inference_registration(self):
        args = build_parser().parse_args([
            "--dataset", str(self.root), "--epochs", "1", "--batch-size", "4",
            "--embedding-dim", "512", "--width", "0.125", "--workers", "1",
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


if __name__ == "__main__":
    unittest.main()
