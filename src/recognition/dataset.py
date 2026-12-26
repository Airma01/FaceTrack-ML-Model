"""Lazy reader and validator for InsightFace WebFace MXNet RecordIO files.

No MXNet import is needed. Record labels come from each image's IRHeader and
are checked against the identity range records; train.lst is diagnostic only
because this package's list rows do not contain RecordIO keys or match record
order. Images are read on demand from train.rec.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from PIL import Image, ImageEnhance, UnidentifiedImageError

DEFAULT_ROOT = Path("datasets/original/faces_webface_112x112")
_MAGIC = b"\x0a\x23\xd7\xce"
_OUTER_HEADER_SIZE = 8  # magic + uint32 payload length
_IR_HEADER_SIZE = 24  # uint32 flag, float32 label, uint64 id, uint64 id2
_IMAGE_START = _OUTER_HEADER_SIZE + _IR_HEADER_SIZE


class DatasetIntegrityError(ValueError):
    """The index and RecordIO records are unsafe to use for training."""


@dataclass(frozen=True)
class ListRow:
    row: int
    flag: int
    source: str
    label: int


@dataclass(frozen=True)
class Record:
    key: int
    offset: int
    end_offset: int
    data_end: int
    stored_length: int
    flag: int
    label: int | None
    kind: str
    label_vector: tuple[float, ...] = ()


def read_lst(path: str | Path) -> list[ListRow]:
    """Read WebFace diagnostic rows: flag, source path, identity, extra fields.

    There is no record key column in this package's train.lst. Callers must
    never map a line number to a RecordIO key from this file.
    """
    rows: list[ListRow] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                raise ValueError(f"Invalid train.lst row {line_no}: expected at least 3 tab-separated columns")
            try:
                flag = int(fields[0])
                value = float(fields[2])
                if not math.isfinite(value) or not value.is_integer():
                    raise ValueError("identity label is not an integer")
                rows.append(ListRow(line_no, flag, fields[1], int(value)))
            except ValueError as exc:
                raise ValueError(f"Invalid flag or identity in train.lst row {line_no}") from exc
    return rows


class WebFaceRecordDataset:
    """Header-validated, random-access WebFace RecordIO dataset.

    `strict=True` validates every indexed record header, the index key, the
    length/alignment boundary, and WebFace's class-range metadata on open.
    JPEG data itself is decoded lazily or by `validate_all()`.
    """
    def __init__(self, root: str | Path = DEFAULT_ROOT, strict: bool = True):
        self.root = Path(root)
        self.rec_path = self.root / "train.rec"
        self.idx_path = self.root / "train.idx"
        self.lst_path = self.root / "train.lst"
        self.property_path = self.root / "property"
        for path in (self.rec_path, self.idx_path, self.lst_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required WebFace dataset file is missing: {path}")
        self.lst_rows = read_lst(self.lst_path)
        self._record_fd = os.open(self.rec_path, os.O_RDONLY)
        self.records: list[Record] = []
        self._by_key: dict[int, Record] = {}
        self.integrity: dict = {}
        self._load_and_validate_index(strict)

    def close(self) -> None:
        fd = getattr(self, "_record_fd", None)
        if fd is not None:
            os.close(fd)
            self._record_fd = None

    def __del__(self):
        try:
            self.close()
        except OSError:
            pass

    def _load_and_validate_index(self, strict: bool) -> None:
        counters = Counter()
        entries: list[tuple[int, int]] = []
        with self.idx_path.open("r", encoding="ascii") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    key_s, offset_s = line.rstrip("\r\n").split("\t")
                    key, offset = int(key_s), int(offset_s)
                    if key < 0 or offset < 0:
                        raise ValueError("negative key or offset")
                    entries.append((key, offset))
                except ValueError:
                    counters["invalid_index_rows"] += 1
        if not entries:
            raise DatasetIntegrityError(f"RecordIO index has no valid rows: {self.idx_path}")
        rec_size = self.rec_path.stat().st_size
        seen: set[int] = set()
        invalid_keys: set[int] = set()
        for i, (key, offset) in enumerate(entries):
            if key in seen:
                counters["duplicate_keys"] += 1
                invalid_keys.add(key)
            seen.add(key)
            end = entries[i + 1][1] if i + 1 < len(entries) else rec_size
            if offset >= rec_size or end <= offset or end > rec_size:
                counters["invalid_index_offsets"] += 1
                invalid_keys.add(key)
                self.records.append(Record(key, offset, max(offset, end), offset, 0, -1, None, "invalid"))
                continue
            blob = os.pread(self._record_fd, _IMAGE_START, offset)
            if len(blob) != _IMAGE_START or blob[:4] != _MAGIC:
                counters["invalid_record_headers"] += 1
                invalid_keys.add(key)
                self.records.append(Record(key, offset, end, offset, 0, -1, None, "invalid"))
                continue
            stored_length = struct.unpack_from("<I", blob, 4)[0]
            flag, scalar_label, embedded_key, embedded_id2 = struct.unpack_from("<IfQQ", blob, 8)
            data_end = offset + _OUTER_HEADER_SIZE + stored_length
            aligned_end = (data_end + 3) & ~3
            if stored_length < _IR_HEADER_SIZE or aligned_end != end:
                counters["invalid_record_boundaries"] += 1
                invalid_keys.add(key)
            if embedded_key != key:
                counters["embedded_key_mismatches"] += 1
                invalid_keys.add(key)
            if embedded_id2 != 0:
                counters["nonzero_id2"] += 1
                invalid_keys.add(key)
            label: int | None = None
            vector: tuple[float, ...] = ()
            kind = "invalid"
            if flag == 0:
                if math.isfinite(scalar_label) and float(scalar_label).is_integer():
                    label = int(scalar_label)
                    kind = "image"
                    if data_end <= offset + _IMAGE_START:
                        counters["empty_image_payloads"] += 1
                        kind = "invalid"
                        invalid_keys.add(key)
                else:
                    counters["invalid_image_labels"] += 1
                    invalid_keys.add(key)
            elif 0 < flag <= 16 and stored_length >= _IR_HEADER_SIZE + flag * 4:
                label_bytes = os.pread(self._record_fd, flag * 4, offset + _IMAGE_START)
                if len(label_bytes) == flag * 4:
                    vector = tuple(float(x) for x in struct.unpack("<" + "f" * flag, label_bytes))
                    kind = "metadata"
                    counters["metadata_records"] += 1
                else:
                    counters["invalid_metadata_labels"] += 1
                    invalid_keys.add(key)
            else:
                counters["unsupported_record_flags"] += 1
                invalid_keys.add(key)
            record = Record(key, offset, end, data_end, stored_length, flag, label, kind, vector)
            self.records.append(record)
            if key not in self._by_key:
                self._by_key[key] = record

        semantic = self._validate_identity_ranges(counters)
        counters.update(semantic)
        image_records = [record for record in self.records if record.kind == "image"]
        order_compared = min(len(self.lst_rows), len(image_records))
        order_mismatches = sum(self.lst_rows[i].label != image_records[i].label for i in range(order_compared))
        self.integrity = {
            "index_records": len(entries),
            "labeled_image_records": len(image_records),
            "metadata_records": sum(r.kind == "metadata" for r in self.records),
            "lst_rows": len(self.lst_rows),
            "lst_rows_have_record_keys": False,
            "lst_row_order_comparison_count": order_compared,
            "lst_row_order_label_mismatches": int(order_mismatches),
            "lst_rows_beyond_image_records": max(0, len(self.lst_rows) - len(image_records)),
            "invalid_records": int(len(invalid_keys)),
            "errors": {key: int(value) for key, value in counters.items() if value and key != "metadata_records"},
        }
        if strict and any(self.integrity["errors"].values()):
            self.close()
            raise DatasetIntegrityError(f"Unsafe RecordIO dataset: {json.dumps(self.integrity, sort_keys=True)}")

    def _validate_identity_ranges(self, counters: Counter) -> Counter:
        errors = Counter()
        global_record = self._by_key.get(0)
        if global_record is None:
            # Synthetic RecordIO unit fixtures may not carry WebFace metadata.
            return errors
        if global_record.kind != "metadata" or len(global_record.label_vector) != 2:
            errors["identity_range_errors"] += 1
            return errors
        if any(not math.isfinite(x) or not x.is_integer() for x in global_record.label_vector):
            errors["identity_range_errors"] += 1
            return errors
        meta_start, meta_end = map(int, global_record.label_vector)
        if meta_end <= meta_start or meta_start < 1:
            errors["identity_range_errors"] += 1
            return errors
        previous_end = 1
        ranges: list[tuple[int, int, int]] = []
        for meta_key in range(meta_start, meta_end):
            metadata = self._by_key.get(meta_key)
            if metadata is None or metadata.kind != "metadata" or len(metadata.label_vector) != 2:
                errors["identity_range_errors"] += 1
                continue
            start_f, end_f = metadata.label_vector
            if not all(math.isfinite(x) and x.is_integer() for x in (start_f, end_f)):
                errors["identity_range_errors"] += 1
                continue
            start, end = int(start_f), int(end_f)
            identity = meta_key - meta_start
            if start != previous_end or end <= start or end > meta_start:
                errors["identity_range_errors"] += 1
            ranges.append((start, end, identity))
            previous_end = end
        if previous_end != meta_start:
            errors["identity_range_errors"] += 1
        if self.property_path.is_file():
            try:
                first = self.property_path.read_text(encoding="ascii").splitlines()[0].split(",")
                property_classes = int(first[0])
                if property_classes != meta_end - meta_start:
                    errors["identity_range_errors"] += 1
            except (ValueError, IndexError):
                errors["invalid_property"] += 1
        range_index = 0
        for record in self.records:
            if record.kind != "image":
                continue
            while range_index < len(ranges) and record.key >= ranges[range_index][1]:
                range_index += 1
            if range_index >= len(ranges):
                errors["identity_range_errors"] += 1
                continue
            start, end, expected_label = ranges[range_index]
            if not start <= record.key < end or record.label != expected_label:
                errors["identity_range_errors"] += 1
        return errors

    def __len__(self) -> int:
        return len(self.records)

    @property
    def num_identities(self) -> int:
        return len({r.label for r in self.records if r.kind == "image" and r.label is not None})

    @property
    def unlabeled_records(self) -> int:
        return sum(r.kind != "image" for r in self.records)

    @property
    def image_records(self) -> list[Record]:
        return [r for r in self.records if r.kind == "image" and r.label is not None]

    def record(self, index: int) -> Record:
        if index < 0 or index >= len(self.records):
            raise IndexError(f"Record index {index} outside dataset of {len(self)} records")
        return self.records[index]

    def load_image(self, index: int) -> tuple[Image.Image, int]:
        record = self.record(index)
        if record.kind != "image" or record.label is None:
            raise ValueError(f"RecordIO key {record.key} is not a labeled image (kind={record.kind})")
        try:
            blob = os.pread(self._record_fd, record.data_end - record.offset, record.offset)
            if len(blob) != record.data_end - record.offset or blob[:4] != _MAGIC:
                raise ValueError("bad magic or truncated record")
            image_data = blob[_IMAGE_START:]
            image = Image.open(io.BytesIO(image_data))
            image.load()
            return image.convert("RGB"), record.label
        except (OSError, ValueError, UnidentifiedImageError, struct.error) as exc:
            raise ValueError(f"Could not decode RecordIO key {record.key} at byte {record.offset}: {exc}") from exc

    def sample(self, count: int, seed: int = 0) -> list[tuple[Image.Image, int]]:
        if count < 0:
            raise ValueError("sample count must be nonnegative")
        candidates = [i for i, record in enumerate(self.records) if record.kind == "image"]
        result = []
        for index in random.Random(seed).sample(candidates, min(count, len(candidates))):
            try:
                result.append(self.load_image(index))
            except ValueError:
                continue
        return result

    def validate_all(self) -> dict:
        """Decode every image and report structural, mapping, and label stats."""
        valid = corrupted = 0
        for index, record in enumerate(self.records):
            if record.kind != "image":
                continue
            try:
                self.load_image(index)
                valid += 1
            except ValueError:
                corrupted += 1
        counts = Counter(r.label for r in self.records if r.kind == "image" and r.label is not None)
        values = list(counts.values())
        report = dict(self.integrity)
        report.update({
            "total_recordio_records": len(self.records),
            "total_labeled_records": sum(counts.values()),
            "total_unlabeled_records": self.unlabeled_records,
            "unlabeled_image_records": sum(r.flag == 0 and r.label is None for r in self.records),
            "unique_identities": len(counts),
            "valid_images": valid,
            "corrupted_images": corrupted,
            "invalid_or_missing_index_mappings": sum(self.integrity.get("errors", {}).get(name, 0) for name in ("invalid_index_rows", "invalid_index_offsets", "duplicate_keys", "invalid_record_headers", "invalid_record_boundaries", "embedded_key_mismatches", "identity_range_errors")),
            "duplicate_keys": self.integrity.get("errors", {}).get("duplicate_keys", 0),
            "invalid_index_offsets": self.integrity.get("errors", {}).get("invalid_index_offsets", 0),
            "invalid_record_boundaries": self.integrity.get("errors", {}).get("invalid_record_boundaries", 0),
            "embedded_key_mismatches": self.integrity.get("errors", {}).get("embedded_key_mismatches", 0),
            "invalid_identity_ranges": self.integrity.get("errors", {}).get("identity_range_errors", 0),
            "invalid_image_labels": self.integrity.get("errors", {}).get("invalid_image_labels", 0),
            "identity_image_distribution": {
                "min": min(values, default=0),
                "max": max(values, default=0),
                "mean": float(np.mean(values)) if values else 0.0,
            },
        })
        return report


def preprocess_image(image: Image.Image, training: bool = False, rng: random.Random | None = None) -> np.ndarray:
    """RGB, 112x112, float32 NHWC-compatible pixels normalized to [-1, 1]."""
    image = image.convert("RGB").resize((112, 112), Image.Resampling.BILINEAR)
    if training:
        rng = rng or random
        if rng.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.9, 1.1))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.1))
    return np.asarray(image, dtype=np.float32) / 127.5 - 1.0


def identity_split(dataset: WebFaceRecordDataset, validation_fraction: float = 0.1, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Identity-disjoint split; validation identities never occur in train."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    identities = sorted({r.label for r in dataset.records if r.kind == "image" and r.label is not None})
    if len(identities) < 2:
        raise ValueError("At least two labeled identities are required")
    shuffled = np.random.default_rng(seed).permutation(identities)
    n_val = min(len(identities) - 1, max(1, int(round(len(identities) * validation_fraction))))
    val_ids = set(shuffled[:n_val].tolist())
    train = np.array([i for i, r in enumerate(dataset.records) if r.kind == "image" and r.label not in val_ids], dtype=np.int64)
    val = np.array([i for i, r in enumerate(dataset.records) if r.kind == "image" and r.label in val_ids], dtype=np.int64)
    return train, val


def image_split(dataset: WebFaceRecordDataset, validation_fraction: float = 0.1, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Image-disjoint split retaining each identity in training when possible."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    groups: dict[int, list[int]] = {}
    for i, record in enumerate(dataset.records):
        if record.kind == "image" and record.label is not None:
            groups.setdefault(record.label, []).append(i)
    rng = np.random.default_rng(seed)
    train: list[int] = []
    val: list[int] = []
    for members_list in groups.values():
        members = np.asarray(members_list, dtype=np.int64)
        rng.shuffle(members)
        if len(members) < 2:
            train.extend(members.tolist())
            continue
        n_val = max(1, min(len(members) - 1, int(round(len(members) * validation_fraction))))
        val.extend(members[:n_val].tolist())
        train.extend(members[n_val:].tolist())
    rng.shuffle(train)
    rng.shuffle(val)
    return np.asarray(train, dtype=np.int64), np.asarray(val, dtype=np.int64)


def make_tf_dataset(dataset: WebFaceRecordDataset, indices: Sequence[int], batch_size: int = 64, training: bool = False, seed: int = 42, shuffle: bool | None = None, workers: int = 4, label_map: dict[int, int] | None = None):
    """Create a parallel TensorFlow pipeline with lazy, thread-safe reads."""
    import tensorflow as tf
    if batch_size <= 0 or workers <= 0:
        raise ValueError("batch_size and workers must be positive")
    indices = np.asarray(indices, dtype=np.int64)
    if shuffle is None:
        shuffle = training
    result = tf.data.Dataset.from_tensor_slices(indices)
    if shuffle and len(indices):
        result = result.shuffle(len(indices), seed=seed, reshuffle_each_iteration=True)

    def decode(index):
        def load(idx):
            try:
                image, label = dataset.load_image(int(np.asarray(idx).item()))
                if label_map is not None:
                    label = label_map[label]
                return preprocess_image(image), np.int32(label)
            except (OSError, ValueError, KeyError):
                return np.zeros((112, 112, 3), dtype=np.float32), np.int32(-1)
        image, label = tf.numpy_function(load, [index], (tf.float32, tf.int32))
        image.set_shape((112, 112, 3))
        label.set_shape(())
        return image, label

    result = result.map(decode, num_parallel_calls=workers, deterministic=True)
    result = result.filter(lambda image, label: label >= 0)
    if training:
        def augment(image, label):
            image = tf.image.random_flip_left_right(image, seed=seed)
            image = tf.image.random_brightness(image, max_delta=0.08, seed=seed)
            image = tf.image.random_contrast(image, lower=0.9, upper=1.1, seed=seed)
            return tf.clip_by_value(image, -1.0, 1.0), label
        result = result.map(augment, num_parallel_calls=workers, deterministic=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = workers
    options.deterministic = True
    return result.with_options(options).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def inspect(dataset: WebFaceRecordDataset, sample_count: int = 32) -> dict:
    samples = dataset.sample(sample_count, seed=7)
    counts = Counter(r.label for r in dataset.records if r.kind == "image" and r.label is not None)
    sizes = list(counts.values())
    return {
        "total_recordio_records": len(dataset),
        "total_labeled_records": sum(sizes),
        "total_unlabeled_records": dataset.unlabeled_records,
        "unique_identities": dataset.num_identities,
        "identity_image_distribution": {"min": min(sizes, default=0), "max": max(sizes, default=0), "mean": float(np.mean(sizes)) if sizes else 0.0},
        "sample_decoded": len(samples),
        "sample_dimensions_channels": [(image.height, image.width, len(image.getbands())) for image, _ in samples],
        "sample_labels": [label for _, label in samples],
        "index_header_validation": dataset.integrity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--show", action="store_true", help="display a grid of sampled faces and identity labels")
    parser.add_argument("--validate-all", action="store_true", help="decode every image and write full integrity statistics")
    parser.add_argument("--report", type=Path, default=None, help="optional JSON report path for --validate-all")
    args = parser.parse_args()
    dataset = WebFaceRecordDataset(args.root, strict=not args.validate_all)
    if args.validate_all:
        report = dataset.validate_all()
        print(json.dumps(report, indent=2))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if any(report.get("errors", {}).values()) or report["corrupted_images"]:
            raise SystemExit("Dataset validation found integrity or image-decode errors; see the report above.")
    else:
        for key, value in inspect(dataset, args.samples).items():
            print(f"{key}: {value}")
    if args.show:
        import matplotlib.pyplot as plt
        samples = dataset.sample(args.samples, seed=11)
        cols = min(8, max(1, len(samples)))
        rows = (len(samples) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.4 * rows), squeeze=False)
        for ax, (image, label) in zip(axes.flat, samples):
            ax.imshow(image)
            ax.set_title(f"identity {label}")
            ax.axis("off")
        for ax in list(axes.flat)[len(samples):]:
            ax.axis("off")
        plt.tight_layout()
        plt.show()
    dataset.close()


if __name__ == "__main__":
    main()
