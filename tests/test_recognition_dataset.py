import io
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.recognition.dataset import WebFaceRecordDataset, identity_split, make_tf_dataset, preprocess_image

_MAGIC = b"\x0a\x23\xd7\xce"


def _fixture(root):
    blobs = []
    for key, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255)), 1):
        stream = io.BytesIO()
        Image.new("RGB", (9, 7), color).save(stream, format="JPEG")
        payload = stream.getvalue()
        header = _MAGIC + struct.pack("<IfQQ", len(payload) + 16, 0.0, key << 32, 0) + b"\0" * 4
        blobs.append(header + payload)
    (root / "train.rec").write_bytes(b"".join(blobs))
    offsets = np.cumsum([0] + [len(x) for x in blobs[:-1]])
    (root / "train.idx").write_text("".join(f"{i + 1}\t{o}\n" for i, o in enumerate(offsets)), encoding="ascii")
    (root / "train.lst").write_text(
        "0\t/source/a.jpg\t10\t0\n0\t/source/b.jpg\t20\t0\n0\t/source/c.jpg\t20\t0\n",
        encoding="utf-8",
    )


class RecognitionDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        _fixture(self.root)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_recordio_decode_labels_and_preprocessing(self):
        ds = WebFaceRecordDataset(self.root)
        image, label = ds.load_image(0)
        self.assertEqual(label, 10)
        self.assertEqual(image.size, (9, 7))
        arr = preprocess_image(image)
        self.assertEqual(arr.shape, (112, 112, 3))
        self.assertEqual(arr.dtype, np.float32)
        self.assertGreaterEqual(float(arr.min()), -1)
        self.assertLessEqual(float(arr.max()), 1)
        self.assertEqual(ds.num_identities, 2)

    def test_reproducible_identity_disjoint_split(self):
        ds = WebFaceRecordDataset(self.root)
        train, val = identity_split(ds, 0.5, seed=3)
        train2, val2 = identity_split(ds, 0.5, seed=3)
        self.assertTrue(np.array_equal(train, train2) and np.array_equal(val, val2))
        train_ids = {ds.record(int(i)).label for i in train}
        val_ids = {ds.record(int(i)).label for i in val}
        self.assertTrue(train_ids.isdisjoint(val_ids))

    def test_tensorflow_batch_generation(self):
        ds = WebFaceRecordDataset(self.root)
        images, labels = next(iter(make_tf_dataset(ds, [0, 1], batch_size=2)))
        self.assertEqual(tuple(images.shape), (2, 112, 112, 3))
        self.assertEqual(labels.numpy().tolist(), [10, 20])

    def test_invalid_index_and_corrupt_record(self):
        ds = WebFaceRecordDataset(self.root)
        with self.assertRaises(IndexError):
            ds.load_image(99)
        rec = self.root / "train.rec"
        blob = bytearray(rec.read_bytes())
        blob[32:36] = b"nope"
        rec.write_bytes(blob)
        with self.assertRaisesRegex(ValueError, "Could not decode"):
            ds.load_image(0)

    def test_missing_file_message(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaisesRegex(FileNotFoundError, "train.rec"):
                WebFaceRecordDataset(Path(empty))


if __name__ == "__main__":
    unittest.main()
