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
    for key, (color, label) in enumerate((((255, 0, 0), 10), ((0, 255, 0), 20), ((0, 0, 255), 20)), 1):
        stream = io.BytesIO()
        Image.new("RGB", (9, 7), color).save(stream, format="JPEG")
        payload = stream.getvalue()
        header = _MAGIC + struct.pack("<I", 24 + len(payload)) + struct.pack("<IfQQ", 0, float(label), key, 0)
        blob = header + payload
        blobs.append(blob + b"\0" * ((-len(blob)) % 4))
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

    def test_recordio_headers_override_unkeyed_list_order_and_ranges_validate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            blobs = []
            entries = []
            offset = 0

            def add_record(key, flag, header_label, payload):
                nonlocal offset
                blob = _MAGIC + struct.pack("<I", 24 + len(payload)) + struct.pack("<IfQQ", flag, header_label, key, 0) + payload
                blob += b"\0" * ((-len(blob)) % 4)
                blobs.append(blob)
                entries.append((key, offset))
                offset += len(blob)

            for key, label in enumerate((0, 0, 1, 1), 1):
                stream = io.BytesIO()
                Image.new("RGB", (8, 8), (label * 100, key, 40)).save(stream, format="JPEG")
                add_record(key, 0, float(label), stream.getvalue())
            add_record(0, 2, 0.0, struct.pack("<ff", 5.0, 7.0))
            add_record(5, 2, 0.0, struct.pack("<ff", 1.0, 3.0))
            add_record(6, 2, 0.0, struct.pack("<ff", 3.0, 5.0))
            (root / "train.rec").write_bytes(b"".join(blobs))
            (root / "train.idx").write_text("".join(f"{k}\t{o}\n" for k, o in entries), encoding="ascii")
            # This row order is intentionally wrong and has no RecordIO key column.
            (root / "train.lst").write_text("0\t/a.jpg\t1\n0\t/b.jpg\t1\n0\t/c.jpg\t0\n0\t/d.jpg\t0\n", encoding="utf-8")
            (root / "property").write_text("2,112,112\n7\n", encoding="ascii")

            ds = WebFaceRecordDataset(root)
            self.assertEqual(ds.load_image(0)[1], 0)
            self.assertEqual(ds.load_image(2)[1], 1)
            self.assertEqual(ds.integrity["lst_row_order_label_mismatches"], 4)
            report = ds.validate_all()
            self.assertEqual(report["valid_images"], 4)
            self.assertEqual(report["corrupted_images"], 0)
            self.assertEqual(report["unique_identities"], 2)
            self.assertEqual(report["identity_image_distribution"], {"min": 2, "max": 2, "mean": 2.0})

    def test_duplicate_record_keys_are_reported(self):
        idx = self.root / "train.idx"
        idx.write_text("1\t0\n2\t100\n2\t200\n", encoding="ascii")
        dataset = WebFaceRecordDataset(self.root, strict=False)
        report = dataset.validate_all()
        self.assertEqual(report["duplicate_keys"], 1)
        self.assertGreater(report["invalid_or_missing_index_mappings"], 0)


if __name__ == "__main__":
    unittest.main()
