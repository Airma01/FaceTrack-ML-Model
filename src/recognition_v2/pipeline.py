"""Manifest-backed 112x112 RGB TensorFlow input pipeline."""
from __future__ import annotations

import csv
from pathlib import Path

import tensorflow as tf


def load_manifest(path: str | Path, image_root: str | Path, training: bool = False, batch_size: int = 16, seed: int = 42, cache: bool = False):
    path, image_root = Path(path), Path(image_root)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    identities = sorted({row["identity"] for row in rows})
    mapping = {identity: i for i, identity in enumerate(identities)}
    files = [str(image_root / row["image"]) for row in rows]
    labels = [mapping[row["identity"]] for row in rows]
    ds = tf.data.Dataset.from_tensor_slices((files, labels))
    if training:
        ds = ds.shuffle(min(len(rows), 8192), seed=seed, reshuffle_each_iteration=True)

    def decode(path_value, label):
        data = tf.io.read_file(path_value)
        image = tf.io.decode_jpeg(data, channels=3)
        image = tf.image.resize(image, (112, 112), method="bilinear", antialias=True)
        return tf.ensure_shape(image / 127.5 - 1.0, (112, 112, 3)), tf.cast(label, tf.int32)

    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=not training)
    if cache:
        ds = ds.cache()
    return ds.batch(batch_size, drop_remainder=training).prefetch(tf.data.AUTOTUNE)
