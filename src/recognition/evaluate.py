"""Evaluate supplied InsightFace verification ``.bin`` benchmarks."""
from __future__ import annotations

import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.recognition.inference import FaceRecognizer
from src.recognition.metrics import cosine_similarity, verification_metrics
from src.recognition.preprocessing import preprocess_bytes

BENCHMARKS = ("lfw", "cfp_ff", "cfp_fp", "agedb_30", "calfw", "cplfw")


def read_verification_bin(path: str | Path) -> tuple[list[tuple[bytes, bytes]], np.ndarray, tuple[int, int]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Verification benchmark not found: {path}")
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Truncated benchmark header in {path}")
    height, width = struct.unpack_from("<ii", raw, 0)
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid benchmark image dimensions in {path}: {height}x{width}")
    pairs, same = [], []
    offset = 8
    while offset < len(raw):
        images = []
        for _ in range(2):
            if offset + 4 > len(raw):
                raise ValueError(f"Truncated image length at byte {offset} in {path}")
            size = struct.unpack_from("<i", raw, offset)[0]
            offset += 4
            if size <= 0 or offset + size > len(raw):
                raise ValueError(f"Invalid image size {size} at byte {offset - 4} in {path}")
            images.append(raw[offset:offset + size])
            offset += size
        if offset >= len(raw):
            raise ValueError(f"Missing pair label at byte {offset} in {path}")
        same.append(bool(raw[offset]))
        offset += 1
        pairs.append((images[0], images[1]))
    return pairs, np.asarray(same, dtype=bool), (height, width)


def evaluate_bin(recognizer: FaceRecognizer, path: str | Path, batch_size: int = 64, folds: int = 10) -> dict:
    pairs, same, dimensions = read_verification_bin(path)
    encoded = [image for pair in pairs for image in pair]
    embeddings = []
    for start in range(0, len(encoded), batch_size):
        batch = np.stack([preprocess_bytes(blob) for blob in encoded[start:start + batch_size]])
        embeddings.extend(recognizer.embed_array(batch))
    vectors = np.asarray(embeddings, dtype=np.float32).reshape((-1, 2, recognizer.embedding_dim))
    scores = cosine_similarity(vectors[:, 0, :], vectors[:, 1, :])
    result = verification_metrics(scores, same, folds=folds)
    result["image_dimensions"] = list(dimensions)
    result["benchmark"] = Path(path).stem
    return result


def evaluate_all(dataset_root: Path, recognizer: FaceRecognizer, output: Path, benchmarks=BENCHMARKS, batch_size=64) -> dict:
    reports = {}
    for name in benchmarks:
        reports[name] = evaluate_bin(recognizer, dataset_root / f"{name}.bin", batch_size=batch_size)
        print(f"{name}: accuracy={reports[name]['accuracy_mean']:.4f} +/- {reports[name]['accuracy_std']:.4f}; TAR@FAR={reports[name]['tar_at_far']}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "verification_report.json").write_text(json.dumps(reports, indent=2))
    with (output / "verification_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("benchmark", "accuracy_mean", "accuracy_std", "num_pairs", "tar_at_far_0.001", "tar_at_far_0.01"))
        for name, report in reports.items():
            writer.writerow((name, report["accuracy_mean"], report["accuracy_std"], report["num_pairs"], report["tar_at_far"].get("0.001"), report["tar_at_far"].get("0.01")))
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("datasets/original/faces_webface_112x112"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/recognition"))
    p.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    p.add_argument("--embedding-dim", type=int, default=512)
    p.add_argument("--width", type=float, default=0.5)
    p.add_argument("--blocks", type=int, nargs=4, default=(1, 1, 1, 1), metavar=("S1", "S2", "S3", "S4"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", choices=("cpu", "gpu", "auto"), default="auto")
    args = p.parse_args()
    gpus = tf.config.list_physical_devices("GPU")
    if args.device == "gpu" and not gpus:
        raise RuntimeError("GPU requested but TensorFlow reports no CUDA GPU")
    device = "/GPU:0" if args.device == "gpu" or (args.device == "auto" and gpus) else "/CPU:0"
    recognizer = FaceRecognizer(args.checkpoint, args.embedding_dim, args.width, device, tuple(args.blocks))
    evaluate_all(args.dataset, recognizer, args.output, args.benchmarks, args.batch_size)


if __name__ == "__main__":
    main()
