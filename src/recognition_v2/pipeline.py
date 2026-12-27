"""Manifest-backed 112x112 RGB TensorFlow input pipeline."""
from __future__ import annotations

import csv
from pathlib import Path

import tensorflow as tf


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    """Read a split-local manifest and validate its identity/class mapping."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"image", "identity", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain columns {sorted(required)}: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    image_to_identity: dict[str, str] = {}
    identity_to_label: dict[str, int] = {}
    label_to_identity: dict[int, str] = {}
    for row_number, row in enumerate(rows, 2):
        image, identity, raw_label = row["image"], row["identity"], row["label"]
        if not isinstance(image, str) or not image or Path(image).name != image or image in image_to_identity:
            raise ValueError(f"Unsafe or duplicate image filename in {path}:{row_number}: {image}")
        if not isinstance(identity, str) or not identity or not isinstance(raw_label, str) or not raw_label.isdigit():
            raise ValueError(f"Missing identity or integer label in {path}:{row_number}")
        label = int(raw_label)
        if identity in identity_to_label and identity_to_label[identity] != label:
            raise ValueError(f"Identity {identity} has inconsistent labels in {path}")
        if label in label_to_identity and label_to_identity[label] != identity:
            raise ValueError(f"Label {label} maps to multiple identities in {path}")
        image_to_identity[image] = identity
        identity_to_label[identity] = label
        label_to_identity[label] = identity
    if set(label_to_identity) != set(range(len(label_to_identity))):
        raise ValueError(f"Labels must be contiguous and zero-based within {path}")
    return rows


def validate_split_manifests(*paths: str | Path) -> None:
    """Reject image or identity overlap across split-local manifests."""
    seen_images: set[str] = set()
    seen_identities: set[str] = set()
    for path in paths:
        if path is None:
            continue
        rows = read_manifest(path)
        images = {row["image"] for row in rows}
        identities = {row["identity"] for row in rows}
        overlap_images = seen_images & images
        overlap_identities = seen_identities & identities
        if overlap_images:
            raise ValueError(f"Image leakage across splits: {sorted(overlap_images)[:3]}")
        if overlap_identities:
            raise ValueError(f"Identity leakage across splits: {sorted(overlap_identities)[:3]}")
        seen_images.update(images)
        seen_identities.update(identities)


def load_manifest(path: str | Path, image_root: str | Path, training: bool = False, batch_size: int = 16, seed: int = 42, cache: bool = False):
    path, image_root = Path(path), Path(image_root)
    rows = read_manifest(path)
    files = [str(image_root / row["image"]) for row in rows]
    labels = [int(row["label"]) for row in rows]
    ds = tf.data.Dataset.from_tensor_slices((files, labels))
    if training:
        ds = ds.shuffle(min(len(rows), 8192), seed=seed, reshuffle_each_iteration=True)

    def decode(path_value, label):
        data = tf.io.read_file(path_value)
        image = tf.io.decode_jpeg(data, channels=3)
        image = tf.image.resize(image, (112, 112), method="bilinear", antialias=True)
        return tf.ensure_shape(image / 127.5 - 1.0, (112, 112, 3)), tf.cast(label, tf.int32)

    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    if cache:
        ds = ds.cache()
    return ds.batch(batch_size, drop_remainder=training).prefetch(tf.data.AUTOTUNE)
