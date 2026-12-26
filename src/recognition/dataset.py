"""Lazy reader and preprocessing for InsightFace WebFace RecordIO data.

This module reads the small text index and seeks into ``train.rec`` on demand;
it never materializes the image archive in memory. MXNet's Python package is
not required (and MXNet 1.9.1 does not support this project's Python 3.14).
"""
from __future__ import annotations

import argparse
import io
import math
import os
import random
import struct
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from PIL import Image, ImageEnhance, UnidentifiedImageError

DEFAULT_ROOT = Path("datasets/original/faces_webface_112x112")
_MAGIC = b"\x0a\x23\xd7\xce"
_HEADER_SIZE = 32  # WebFace's magic + 24 byte IRHeader + 4 byte zero prefix


@dataclass(frozen=True)
class Record:
    key: int
    offset: int
    label: int | None
    source: str | None = None


def read_lst(path: Path) -> dict[int, tuple[int, str]]:
    """Return RecordIO key -> (identity, source path) from this WebFace .lst.

    WebFace's rows are ``header_label, source_path, identity, ...``. The first
    field is zero in this release and is not an index. Rows correspond by
    order to sequential one-based RecordIO keys; remaining columns contain
    detector boxes and five facial landmarks.
    """
    labels: dict[int, tuple[int, str]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                raise ValueError(f"Invalid train.lst row {line_no}: expected at least 3 tab-separated columns")
            try:
                int(fields[0])  # validate the header-label column, not an index
                key = line_no
                identity_value = float(fields[2])
                if not math.isfinite(identity_value) or not identity_value.is_integer():
                    raise ValueError("identity label must be a finite integer")
                identity = int(identity_value)
            except ValueError as exc:
                raise ValueError(f"Invalid header label or identity in train.lst row {line_no}") from exc
            if key in labels:
                raise ValueError(f"Duplicate train.lst record key {key} (row {line_no})")
            labels[key] = (identity, fields[1])
    return labels


class WebFaceRecordDataset:
    """Random-access reader for ``train.rec``, ``train.idx`` and ``train.lst``."""
    def __init__(self, root: str | Path = DEFAULT_ROOT):
        self.root = Path(root)
        self.rec_path, self.idx_path, self.lst_path = (self.root / n for n in ("train.rec", "train.idx", "train.lst"))
        for path in (self.rec_path, self.idx_path, self.lst_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required WebFace dataset file is missing: {path}")
        self.labels = read_lst(self.lst_path)
        offsets: list[tuple[int, int]] = []
        with self.idx_path.open("r", encoding="ascii") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    key_s, offset_s = line.rstrip("\n").split("\t")
                    key, offset = int(key_s), int(offset_s)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid train.idx row {line_no}: {line.rstrip()!r}") from exc
                if key < 0 or offset < 0:
                    raise ValueError(f"Invalid key/offset in train.idx row {line_no}")
                offsets.append((key, offset))
        if not offsets:
            raise ValueError(f"RecordIO index is empty: {self.idx_path}")
        self.records: list[Record] = []
        seen: set[int] = set()
        rec_size = self.rec_path.stat().st_size
        for i, (key, offset) in enumerate(offsets):
            if key in seen:
                raise ValueError(f"Duplicate RecordIO index key {key}")
            seen.add(key)
            end = offsets[i + 1][1] if i + 1 < len(offsets) else rec_size
            if offset >= rec_size or end <= offset or end > rec_size:
                raise ValueError(f"Invalid RecordIO offset range for key {key}: {offset}..{end}")
            metadata = self.labels.get(key)
            self.records.append(Record(key, offset, metadata[0] if metadata else None, metadata[1] if metadata else None))
        # Validate the important relationship once: first index offset, magic,
        # and the internal record id agree for the supplied WebFace packaging.
        with self.rec_path.open("rb") as stream:
            for record in self.records[: min(3, len(self.records))]:
                stream.seek(record.offset)
                raw = stream.read(_HEADER_SIZE)
                if len(raw) != _HEADER_SIZE or raw[:4] != _MAGIC:
                    raise ValueError(f"Invalid RecordIO magic/header at key {record.key}, byte {record.offset}")
                # This WebFace writer stores the sequence key in the upper
                # 32 bits of IRHeader.id (id2 is zero), unlike vanilla MXNet.
                internal_id = struct.unpack_from("<Q", raw, 12)[0] >> 32
                if internal_id != record.key:
                    raise ValueError(f"RecordIO key mismatch at byte {record.offset}: index={record.key}, record={internal_id}")
        self._record_fd = os.open(self.rec_path, os.O_RDONLY)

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

    def __len__(self) -> int:
        return len(self.records)

    @property
    def num_identities(self) -> int:
        return len({r.label for r in self.records if r.label is not None})

    @property
    def unlabeled_records(self) -> int:
        return sum(r.label is None for r in self.records)

    def record(self, index: int) -> Record:
        if index < 0:
            raise IndexError(f"Record index {index} outside dataset of {len(self)} records")
        try:
            return self.records[index]
        except IndexError as exc:
            raise IndexError(f"Record index {index} outside dataset of {len(self)} records") from exc

    def load_image(self, index: int) -> tuple[Image.Image, int]:
        record = self.record(index)
        if record.label is None:
            raise ValueError(f"No train.lst identity metadata for RecordIO key {record.key}")
        end = self.records[index + 1].offset if index + 1 < len(self.records) else self.rec_path.stat().st_size
        try:
            blob = os.pread(self._record_fd, end - record.offset, record.offset)
            if len(blob) < _HEADER_SIZE or blob[:4] != _MAGIC:
                raise ValueError("bad magic or truncated header")
            image = Image.open(io.BytesIO(blob[_HEADER_SIZE:]))
            image.load()
            return image.convert("RGB"), record.label
        except (OSError, ValueError, UnidentifiedImageError, struct.error) as exc:
            raise ValueError(f"Could not decode RecordIO key {record.key} at byte {record.offset}: {exc}") from exc

    def sample(self, count: int, seed: int = 0) -> list[tuple[Image.Image, int]]:
        if count < 0:
            raise ValueError("sample count must be nonnegative")
        candidates = [i for i, r in enumerate(self.records) if r.label is not None]
        chosen = random.Random(seed).sample(candidates, min(count, len(candidates)))
        result = []
        for i in chosen:
            try:
                result.append(self.load_image(i))
            except ValueError:
                continue
        return result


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
    """Reproducible identity-disjoint split; validation identities never train."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    identities = sorted({r.label for r in dataset.records if r.label is not None})
    if len(identities) < 2:
        raise ValueError("At least two labeled identities are required for identity-disjoint splitting")
    shuffled = np.random.default_rng(seed).permutation(identities)
    n_val = min(len(identities) - 1, max(1, int(round(len(identities) * validation_fraction))))
    val_ids = set(shuffled[:n_val].tolist())
    train = np.array([i for i, r in enumerate(dataset.records) if r.label is not None and r.label not in val_ids], dtype=np.int64)
    val = np.array([i for i, r in enumerate(dataset.records) if r.label in val_ids], dtype=np.int64)
    return train, val


def image_split(dataset: WebFaceRecordDataset, validation_fraction: float = 0.1, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Reproducible image-disjoint split retaining each identity in train.

    This split is appropriate for ArcFace's closed-set classifier. Identities
    are shared between train and validation, but individual images are not.
    Singleton identities remain in training because they cannot be split.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    groups: dict[int, list[int]] = {}
    for i, record in enumerate(dataset.records):
        if record.label is not None:
            groups.setdefault(record.label, []).append(i)
    rng = np.random.default_rng(seed)
    train: list[int] = []
    val: list[int] = []
    for label in sorted(groups):
        members = np.asarray(groups[label], dtype=np.int64)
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
    """Create a parallel TensorFlow data pipeline; each worker decodes lazily."""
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
            except (OSError, ValueError):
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
    options.threading.private_threadpool_size = max(1, workers)
    options.deterministic = True
    return result.with_options(options).batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def inspect(dataset: WebFaceRecordDataset, sample_count: int = 32) -> dict:
    dims: list[tuple[int, int, int]] = []
    good = 0
    for image, _ in dataset.sample(sample_count, seed=7):
        dims.append((image.height, image.width, len(image.getbands())))
        good += 1
    counts = Counter(r.label for r in dataset.records if r.label is not None)
    per_identity = list(counts.values())
    return {"indexed_records": len(dataset), "unique_identities": dataset.num_identities, "labeled_records": len(dataset) - dataset.unlabeled_records, "unlabeled_records": dataset.unlabeled_records, "images_per_identity": {"min": min(per_identity, default=0), "max": max(per_identity, default=0), "mean": float(np.mean(per_identity)) if per_identity else 0.0}, "sample_decoded": good, "sample_corrupted": min(sample_count, len(dataset) - dataset.unlabeled_records) - good, "sample_dimensions_channels": dims, "sample_labels": [label for _, label in dataset.sample(min(sample_count, 8), seed=11)]}


def validate_all(dataset: WebFaceRecordDataset) -> dict:
    """Decode every labeled record and count valid/corrupt images (slow full scan)."""
    valid = corrupted = 0
    for index, record in enumerate(dataset.records):
        if record.label is None:
            continue
        try:
            dataset.load_image(index)
            valid += 1
        except ValueError:
            corrupted += 1
    return {"valid_images": valid, "corrupted_labeled_records": corrupted}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--show", action="store_true", help="display a grid of sampled faces and identity labels")
    parser.add_argument("--validate-all", action="store_true", help="decode all labeled records to count valid and corrupt images (slow)")
    args = parser.parse_args()
    data = WebFaceRecordDataset(args.root)
    report = inspect(data, args.samples)
    for key, value in report.items():
        print(f"{key}: {value}")
    if args.validate_all:
        print(f"full_decode_scan: {validate_all(data)}")
    if args.show:
        import matplotlib.pyplot as plt
        samples = data.sample(args.samples, seed=11)
        cols = min(8, max(1, len(samples)))
        rows = (len(samples) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.4 * rows), squeeze=False)
        for ax, (image, label) in zip(axes.flat, samples):
            ax.imshow(image); ax.set_title(f"identity {label}"); ax.axis("off")
        for ax in list(axes.flat)[len(samples):]: ax.axis("off")
        plt.tight_layout(); plt.show()


if __name__ == "__main__":
    main()
