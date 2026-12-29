"""CelebA identity annotation parsing and reproducible manifest preparation."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError


def read_identity_annotations(path: str | Path, allow_duplicate_records: bool = False) -> list[tuple[str, str]]:
    """Parse CelebA identity_CelebA.txt rows (filename identity_id)."""
    rows = []
    seen = {}
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 2:
            raise ValueError(f"Invalid identity annotation row {line_no}: expected filename and identity")
        name, identity = fields
        if Path(name).name != name:
            raise ValueError(f"Unsafe image filename in row {line_no}: {name}")
        if not identity.isdigit() or int(identity) < 1:
            raise ValueError(f"Invalid identity in row {line_no}: {identity}")
        if name in seen:
            if seen[name] != identity:
                raise ValueError(f"Conflicting identity annotation for {name} in row {line_no}")
            if not allow_duplicate_records:
                raise ValueError(f"Duplicate image record in row {line_no}: {name}")
        else:
            seen[name] = identity
        rows.append((name, identity))
    return rows


def _resolve_image_dir(image_dir: Path, rows: list[tuple[str, str]]) -> Path:
    """Resolve a nested image directory by matching a bounded annotation sample."""
    probe = {name for name, _ in rows[:64]}
    if not probe or sum((image_dir / name).is_file() for name in probe):
        return image_dir

    best_dir, best_matches = image_dir, 0
    for current, _, filenames in os.walk(image_dir):
        matches = len(probe.intersection(filenames))
        if matches > best_matches:
            best_dir, best_matches = Path(current), matches
            if matches == len(probe):
                break
    return best_dir if best_matches else image_dir


def _allocate_identity_counts(target_counts: dict[str, int], available: int, average_images: float, min_per_identity: int) -> dict[str, int]:
    minimums = {
        "train": max(2, math.ceil(target_counts["train"] / average_images)),
        "validation": max(2, math.ceil(target_counts["validation"] / average_images)),
        "test": max(1, math.ceil(target_counts["test"] / average_images)),
    }
    maximums = {split: count // min_per_identity for split, count in target_counts.items()}
    if any(maximums[split] < minimum for split, minimum in minimums.items()):
        raise ValueError("Image quotas are too small for the minimum identities per split")

    minimum_budget = sum(minimums.values())
    target_budget = max(minimum_budget, math.ceil(sum(target_counts.values()) / average_images * 1.25))
    budget = min(available, sum(maximums.values()), target_budget)
    if budget < minimum_budget:
        raise ValueError("Not enough eligible identities for disjoint train, validation, and test splits")

    allocation = minimums.copy()
    while sum(allocation.values()) < budget:
        available_splits = [split for split in target_counts if allocation[split] < maximums[split]]
        if not available_splits:
            break
        split = max(
            available_splits,
            key=lambda key: target_counts[key] / sum(target_counts.values()) - allocation[key] / budget,
        )
        allocation[split] += 1
    return allocation


def prepare_manifests(image_dir: str | Path, identity_file: str | Path, output_dir: str | Path, target_images: int = 50000, seed: int = 42, min_per_identity: int = 2, validation_fraction: float = 0.1, test_fraction: float = 0.1) -> dict:
    image_dir, output_dir = Path(image_dir), Path(output_dir)
    if target_images < 5 * min_per_identity or min_per_identity < 2 or validation_fraction <= 0 or test_fraction <= 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Need at least two images per identity and valid nonzero split fractions")
    rows = read_identity_annotations(identity_file, allow_duplicate_records=True)
    annotation_records = len(rows)
    counts = Counter(name for name, _ in rows)
    duplicates = sum(n - 1 for n in counts.values() if n > 1)
    rows = list(dict.fromkeys(rows))
    image_dir = _resolve_image_dir(image_dir, rows)
    candidates, missing, corrupt = [], [], []
    for name, identity in rows:
        path = image_dir / name
        if not path.is_file():
            missing.append(name)
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, UnidentifiedImageError, ValueError):
            corrupt.append(name)
            continue
        candidates.append((name, identity))
    by_identity = defaultdict(list)
    for name, identity in candidates:
        by_identity[identity].append(name)
    eligible = {i: names for i, names in by_identity.items() if len(names) >= min_per_identity}
    if sum(len(v) for v in eligible.values()) < target_images:
        raise ValueError(f"Only {sum(len(v) for v in eligible.values())} valid images have >= {min_per_identity} images per identity; cannot select {target_images}")
    rng = random.Random(seed)
    identities = sorted(eligible)
    if len(identities) < 5:
        raise ValueError("Need at least five eligible identities for two training, two validation, and one test identity")
    target_counts = {
        "validation": max(2 * min_per_identity, int(target_images * validation_fraction)),
        "test": max(min_per_identity, int(target_images * test_fraction)),
    }
    target_counts["train"] = target_images - target_counts["validation"] - target_counts["test"]
    if target_counts["train"] < 2 * min_per_identity:
        raise ValueError("Target image count is too small for split fractions and minimum per-identity samples")
    total_eligible_images = sum(map(len, eligible.values()))
    identity_counts = _allocate_identity_counts(
        target_counts,
        len(identities),
        total_eligible_images / len(identities),
        min_per_identity,
    )
    split_ids = None
    best_capacity = {"train": 0, "validation": 0, "test": 0}
    best_score = -1.0
    for _ in range(128):
        shuffled = list(identities)
        rng.shuffle(shuffled)
        n_train = identity_counts["train"]
        n_val = identity_counts["validation"]
        candidate = {
            "train": set(shuffled[:n_train]),
            "validation": set(shuffled[n_train:n_train + n_val]),
            "test": set(shuffled[n_train + n_val:n_train + n_val + identity_counts["test"]]),
        }
        capacity = {key: sum(len(eligible[identity]) for identity in ids) for key, ids in candidate.items()}
        minimum = {key: len(candidate[key]) * min_per_identity for key in candidate}
        if all(minimum[key] <= target_counts[key] <= capacity[key] for key in candidate):
            split_ids = candidate
            break
        score = min(capacity[key] / target_counts[key] for key in capacity)
        if score > best_score:
            best_capacity = capacity
            best_score = score
    if split_ids is None:
        raise ValueError(
            f"No identity-disjoint split met exact image quotas after 128 seeded attempts; "
            f"best split capacities were {best_capacity}, requested {target_counts}"
        )
    splits = {key: [] for key in split_ids}
    for split, ids in split_ids.items():
        for identity in ids:
            names = list(eligible[identity])
            rng.shuffle(names)
            splits[split].extend((name, identity) for name in names)
    # Select exactly the requested total, preserving at least two samples per selected identity.
    selected = {}
    for split, records in splits.items():
        rng.shuffle(records)
        minimum = defaultdict(list)
        for name, identity in records:
            if len(minimum[identity]) < min_per_identity:
                minimum[identity].append((name, identity))
        base = [item for group in minimum.values() for item in group]
        if len(base) > target_counts[split]:
            raise ValueError(f"Split {split} needs {len(base)} images to retain {min_per_identity} per identity, above its {target_counts[split]} target")
        base_names = {name for name, _ in base}
        extras = [item for item in records if item[0] not in base_names]
        count = target_counts[split]
        if len(records) < count:
            raise ValueError(f"Split {split} has only {len(records)} valid images for {count} requested")
        selected[split] = base + extras[:count - len(base)]
    image_labels = {
        split: {identity: i for i, identity in enumerate(sorted(ids))}
        for split, ids in split_ids.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, records in selected.items():
        with (output_dir / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "identity", "label"))
            writer.writerows((name, identity, image_labels[split][identity]) for name, identity in sorted(records))
    stats = {
        "annotation_records": annotation_records,
        "unique_annotation_records": len(rows),
        "valid_images": len(candidates),
        "missing_images": len(missing),
        "corrupt_images": len(corrupt),
        "duplicate_records": duplicates,
        "unique_identities": len(by_identity),
        "eligible_identities": len(eligible),
        "image_root": str(image_dir),
        "images_per_identity": {
            "min": min(map(len, by_identity.values()), default=0),
            "max": max(map(len, by_identity.values()), default=0),
            "mean": (sum(map(len, by_identity.values())) / len(by_identity)) if by_identity else 0,
        },
        "selected": {k: len(v) for k, v in selected.items()},
        "split_identities": {k: len(v) for k, v in split_ids.items()},
        "split_identity_sets": {k: sorted(v) for k, v in split_ids.items()},
        "split_label_scope": "labels are zero-based and local to each split",
        "seed": seed,
        "image_size": [112, 112],
        "image_color": "RGB",
        "identity_source": str(Path(identity_file)),
    }
    (output_dir / "dataset_report.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--identity-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("datasets/processed/celeba_recognition_v2"))
    parser.add_argument("--target-images", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare_manifests(args.images, args.identity_file, args.output, args.target_images, args.seed), indent=2))


if __name__ == "__main__":
    main()
