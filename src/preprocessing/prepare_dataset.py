"""
Stage 1 – Dataset Preparation Pipeline
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import List, Dict, Any, Optional

from tqdm import tqdm

import config
from src.preprocessing.annotation_parser import (
    parse_wider_annotation_file,
    ImageAnnotation,
    BoundingBox,
)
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


def main(subset: Optional[int] = None) -> None:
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
    args = parser.parse_args()
    main(subset=args.subset)