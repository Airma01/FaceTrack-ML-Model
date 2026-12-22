"""
Stage 1 – Dataset Preparation Pipeline

    python -m src.preprocessing.prepare_dataset                      # WIDER only
    python -m src.preprocessing.prepare_dataset --dataset aflw2000
    python -m src.preprocessing.prepare_dataset --dataset combined
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
from tqdm import tqdm

import config
from src.preprocessing.annotation_parser import (
    parse_wider_annotation_file,
    ImageAnnotation,
    BoundingBox,
    box_is_clipped,
    find_aflw_pairs,
    parse_aflw_annotation,
)
from src.models.face_detector import encode_boxes_to_grid
from src.preprocessing.image_preprocessor import load_image, resize_with_boxes

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("prepare_dataset")


def annotation_to_dict(
    ann: ImageAnnotation,
    scaled_boxes: List[BoundingBox],
    target_size: int,
) -> Dict[str, Any]:
    return {
        "image_path": ann.image_path,
        "original_width": ann.original_width,
        "original_height": ann.original_height,
        "target_size": target_size,
        "num_faces": len(scaled_boxes),
        "boxes": [b.to_list() for b in scaled_boxes],
    }


def process_split(
    annot_path: Path,
    images_root: Path,
    output_json: Path,
    target_size: int,
    max_faces: int,
    subset_size: Optional[int] = None,
    seed: int = 42,
) -> int:
    logger.info("Parsing annotations from %s", annot_path)
    annotations = parse_wider_annotation_file(annot_path, images_root=None)

    if subset_size is not None and subset_size < len(annotations):
        random.seed(seed)
        annotations = random.sample(annotations, subset_size)
        logger.info("Using random subset of %d images", subset_size)

    processed: List[Dict[str, Any]] = []
    skipped = 0
    images_over_face_capacity = 0
    annotations_over_face_capacity = 0

    for ann in tqdm(annotations, desc=f"Processing {annot_path.stem}"):
        img_path = images_root / ann.image_path
        img = load_image(img_path)
        if img is None:
            skipped += 1
            continue

        ann.original_height, ann.original_width = img.shape[:2]
        _, scaled_boxes = resize_with_boxes(img, ann.boxes, target_size)

        if len(scaled_boxes) > max_faces:
            images_over_face_capacity += 1
            annotations_over_face_capacity += len(scaled_boxes) - max_faces

        sample = annotation_to_dict(ann, scaled_boxes, target_size)
        processed.append(sample)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(processed, f, indent=2)

    logger.info(
        "Wrote %d samples to %s (skipped %d missing images; retained all faces; "
        "%d images / %d faces exceed the configured padding capacity of %d)",
        len(processed), output_json, skipped, images_over_face_capacity,
        annotations_over_face_capacity, max_faces,
    )
    return len(processed)


def split_statistics(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Face-size and grid-collision statistics, per source."""
    report: Dict[str, Any] = {}
    for source in sorted({s["source"] for s in samples}):
        group = [s for s in samples if s["source"] == source]
        faces = encoded = collision_cells = 0
        widths: List[float] = []
        heights: List[float] = []
        for sample in group:
            boxes = np.array(sample["boxes"], dtype=np.float32).reshape(-1, 4)
            faces += len(boxes)
            widths.extend(boxes[:, 2].tolist())
            heights.extend(boxes[:, 3].tolist())
            target = encode_boxes_to_grid(boxes)
            encoded += int((target[..., 0] > 0.5).sum())
            cell = config.INPUT_SIZE / config.GRID_SIZE
            centres = (boxes[:, :2] + boxes[:, 2:] / 2) // cell
            centres = np.clip(centres, 0, config.GRID_SIZE - 1)
            if len(centres):
                _, counts = np.unique(centres, axis=0, return_counts=True)
                collision_cells += int((counts > 1).sum())
        longest = np.maximum(widths, heights) if widths else np.zeros(0)
        report[source] = {
            "images": len(group),
            "ground_truth_faces": faces,
            "encoded_faces": encoded,
            "dropped_faces": faces - encoded,
            "collision_cells": collision_cells,
            "collision_rate": (faces - encoded) / faces if faces else 0.0,
            "box_width_at_input_size": _summary(widths),
            "box_height_at_input_size": _summary(heights),
            "faces_by_longest_side": {
                "under_16px": int((longest < 16).sum()),
                "16_to_32px": int(((longest >= 16) & (longest < 32)).sum()),
                "32_to_96px": int(((longest >= 32) & (longest < 96)).sum()),
                "96px_and_up": int((longest >= 96).sum()),
            },
        }
    return report


def _summary(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
    }


def check_no_leakage(
    train: List[Dict[str, Any]], *val_splits: List[Dict[str, Any]]
) -> None:
    """
    Fail on repeated training paths or a path shared between train and
    validation. WIDER train and val live in different folders, so only AFLW2000
    paths can refer to the same file across splits.
    """
    train_keys = [(s.get("source"), s["image_path"]) for s in train]
    if len(train_keys) != len(set(train_keys)):
        raise ValueError("Duplicate image paths in the training split")
    shared = {k for k in train_keys if k[0] == "AFLW2000"} & {
        (s.get("source"), s["image_path"]) for split in val_splits for s in split
    }
    if shared:
        raise ValueError(f"Validation images found in training: {sorted(shared)[:5]}")
    for split in val_splits:
        keys = [s["image_path"] for s in split]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate image paths in a validation split")


def process_aflw(
    root: Path,
    target_size: int,
    val_fraction: float,
    seed: int,
    margins,
    subset_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Parse, validate and split AFLW2000. Returns train/val samples and a report."""
    pairs, missing = find_aflw_pairs(root)
    image_files = len(pairs) + len(missing["images_without_mat"])
    mat_files = len(pairs) + len(missing["mats_without_image"])
    for kind, names in missing.items():
        if names:
            logger.warning("AFLW2000 %s (%d): %s", kind, len(names), ", ".join(names[:20]))
    if not pairs:
        raise FileNotFoundError(f"No matching .jpg/.mat pairs in {root}")
    if subset_size is not None and subset_size < len(pairs):
        pairs = random.Random(seed).sample(pairs, subset_size)

    samples: List[Dict[str, Any]] = []
    invalid: Dict[str, str] = {}
    unreadable: List[str] = []
    duplicates: List[str] = []
    keys_used: Dict[str, int] = {}
    original_sizes: List[List[float]] = []
    hashes = set()
    clipped = 0

    for image_path, mat_path in tqdm(sorted(pairs), desc="Processing AFLW2000"):
        img = load_image(image_path)
        if img is None:
            unreadable.append(image_path.name)
            continue
        # Identical images must not end up on both sides of the split.
        digest = hashlib.md5(image_path.read_bytes()).hexdigest()
        if digest in hashes:
            duplicates.append(image_path.name)
            continue
        height, width = img.shape[:2]
        box, info = parse_aflw_annotation(mat_path, width, height, margins)
        if box is None:
            invalid[mat_path.name] = info
            continue
        hashes.add(digest)
        keys_used[info] = keys_used.get(info, 0) + 1
        clipped += box_is_clipped(mat_path, info, width, height, margins)
        original_sizes.append([box.w, box.h])
        ann = ImageAnnotation(
            image_path=image_path.name, boxes=[box],
            original_width=width, original_height=height,
        )
        _, scaled = resize_with_boxes(img, ann.boxes, target_size)
        sample = annotation_to_dict(ann, scaled, target_size)
        sample["source"] = "AFLW2000"
        samples.append(sample)

    if len(samples) < 2:
        raise ValueError(f"Fewer than 2 valid AFLW2000 samples. Problems: {invalid}")

    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    n_val = max(1, int(round(len(samples) * val_fraction)))
    val = [samples[i] for i in sorted(order[:n_val])]
    train = [samples[i] for i in sorted(order[n_val:])]

    for name, reason in invalid.items():
        logger.warning("Skipped %s: %s", name, reason)
    report = {
        "image_files": image_files,
        "mat_files": mat_files,
        "pairs_found": len(pairs),
        "clipped_boxes": clipped,
        "clipped_percent": 100.0 * clipped / len(samples),
        "box_area_original_pixels": _summary([w * h for w, h in original_sizes]),
        "valid": len(samples),
        "train": len(train),
        "val": len(val),
        "landmark_key_used": keys_used,
        "invalid_annotations": invalid,
        "unreadable_images": unreadable,
        "duplicate_images_skipped": duplicates,
        "missing_pairs": missing,
        "box_margins_left_top_right_bottom": list(margins),
        "box_width_original_pixels": _summary([w for w, _ in original_sizes]),
        "box_height_original_pixels": _summary([h for _, h in original_sizes]),
        "seed": seed,
    }
    logger.info(
        "AFLW2000: %d pairs, %d valid (%d train / %d val); %d invalid annotations, "
        "%d unreadable, %d duplicates, %d images without .mat, %d .mat without image",
        len(pairs), len(samples), len(train), len(val), len(invalid),
        len(unreadable), len(duplicates),
        len(missing["images_without_mat"]), len(missing["mats_without_image"]),
    )
    check_no_leakage(train, val)
    logger.info(
        "AFLW2000 boxes (original pixels): mean w=%.2f h=%.2f area=%.0f; clipped %.1f%%",
        report["box_width_original_pixels"]["mean"],
        report["box_height_original_pixels"]["mean"],
        report["box_area_original_pixels"]["mean"],
        report["clipped_percent"],
    )
    return {"train": train, "val": val, "report": report}


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def prepare_aflw(subset: Optional[int] = None) -> Dict[str, Any]:
    """AFLW2000 only. Writes under datasets/processed/aflw2000/."""
    aflw = process_aflw(
        config.AFLW_ROOT, config.INPUT_SIZE, config.AFLW_VAL_FRACTION,
        config.SEED, config.AFLW_BOX_MARGINS, subset,
    )
    _write_json(config.AFLW_TRAIN_JSON, aflw["train"])
    _write_json(config.AFLW_VAL_JSON, aflw["val"])
    stats = {
        "aflw2000": aflw["report"],
        "train": split_statistics(aflw["train"]),
        "val": split_statistics(aflw["val"]),
    }
    _write_json(config.AFLW_STATS_JSON, stats)
    logger.info("Statistics written to %s", config.AFLW_STATS_JSON)
    return stats


def prepare_combined(
    subset: Optional[int] = None,
    wider_train_subset: Optional[int] = None,
    full_wider: bool = False,
) -> Dict[str, Any]:
    """
    WIDER train + AFLW2000 train, with separate validation files.

    WIDER uses the existing process_split() into temporary files under the
    combined directory, so the WIDER-only JSON files are never touched.
    `subset` limits every split (quick tests).
    """
    out = config.COMBINED_DATASET_ROOT
    train_limit = wider_train_subset or config.COMBINED_WIDER_TRAIN_SUBSET
    if full_wider:
        train_limit = None

    wider: Dict[str, List[Dict[str, Any]]] = {}
    for split, annot, images, limit, seed in (
        ("train", config.WIDER_TRAIN_ANNOT, config.WIDER_TRAIN_IMAGES,
         train_limit, config.SEED),
        ("val", config.WIDER_VAL_ANNOT, config.WIDER_VAL_IMAGES,
         config.COMBINED_WIDER_VAL_SUBSET, config.SEED + 1),
    ):
        tmp = out / f".wider_{split}.tmp.json"
        process_split(
            annot, images, tmp, config.INPUT_SIZE, config.MAX_FACES_PER_IMAGE,
            subset_size=subset or limit, seed=seed,
        )
        with open(tmp, "r", encoding="utf-8") as f:
            wider[split] = json.load(f)
        tmp.unlink()
        for sample in wider[split]:
            sample["source"] = "WIDER_FACE"
        if not wider[split]:
            raise FileNotFoundError(f"No WIDER {split} images found under {images}")

    aflw = process_aflw(
        config.AFLW_ROOT, config.INPUT_SIZE, config.AFLW_VAL_FRACTION,
        config.SEED, config.AFLW_BOX_MARGINS, subset,
    )
    train = wider["train"] + aflw["train"]
    check_no_leakage(train, wider["val"], aflw["val"])
    _write_json(config.COMBINED_TRAIN_JSON, train)
    _write_json(config.COMBINED_VAL_WIDER_JSON, wider["val"])
    _write_json(config.COMBINED_VAL_AFLW_JSON, aflw["val"])

    stats = {
        "counts": {
            "wider_train": len(wider["train"]),
            "aflw_train": len(aflw["train"]),
            "combined_train": len(train),
            "wider_val": len(wider["val"]),
            "aflw_val": len(aflw["val"]),
        },
        "aflw2000": aflw["report"],
        "train": split_statistics(train),
        "val_wider": split_statistics(wider["val"]),
        "val_aflw": split_statistics(aflw["val"]),
    }
    _write_json(config.COMBINED_STATS_JSON, stats)
    logger.info("Counts: %s", stats["counts"])
    for split in ("train", "val_wider", "val_aflw"):
        for source, s in stats[split].items():
            logger.info(
                "%s / %s: faces=%d encoded=%d dropped=%d (%.1f%%) collision cells=%d sizes=%s",
                split, source, s["ground_truth_faces"], s["encoded_faces"],
                s["dropped_faces"], 100 * s["collision_rate"],
                s["collision_cells"], s["faces_by_longest_side"],
            )
    logger.info("Statistics written to %s", config.COMBINED_STATS_JSON)
    return stats


def main(
    subset: Optional[int] = None,
    dataset: str = "wider",
    wider_train_subset: Optional[int] = None,
    full_wider: bool = False,
) -> None:
    if dataset == "aflw2000":
        prepare_aflw(subset)
        return
    if dataset == "combined":
        prepare_combined(subset, wider_train_subset, full_wider)
        return
    logger.info("=== FaceTrack Stage 1: Dataset Preparation ===")

    n_train = process_split(
        annot_path=config.WIDER_TRAIN_ANNOT,
        images_root=config.WIDER_TRAIN_IMAGES,
        output_json=config.PROCESSED_TRAIN_JSON,
        target_size=config.INPUT_SIZE,
        max_faces=config.MAX_FACES_PER_IMAGE,
        subset_size=subset or config.TRAIN_SUBSET_SIZE,
        seed=config.SEED,
    )

    n_val = process_split(
        annot_path=config.WIDER_VAL_ANNOT,
        images_root=config.WIDER_VAL_IMAGES,
        output_json=config.PROCESSED_VAL_JSON,
        target_size=config.INPUT_SIZE,
        max_faces=config.MAX_FACES_PER_IMAGE,
        subset_size=subset or config.VAL_SUBSET_SIZE,
        seed=config.SEED + 1,
    )

    logger.info("Finished. Train samples: %d | Val samples: %d", n_train, n_val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--dataset", choices=["wider", "aflw2000", "combined"], default="wider")
    parser.add_argument("--wider-train-subset", type=int, default=None)
    parser.add_argument("--full-wider", action="store_true",
                        help="combined: use every WIDER training image")
    args = parser.parse_args()
    main(args.subset, args.dataset, args.wider_train_subset, args.full_wider)
