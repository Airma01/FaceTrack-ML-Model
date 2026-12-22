"""
Checks to run before full training.

    python -m tools.verify loader                # one batch per combined split
    python -m tools.verify snapshot              # record existing checkpoints
    python -m tools.verify checkpoints           # confirm they are unchanged
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

import config

SNAPSHOT = config.RESULTS_DIR / "wider_checkpoint_snapshot.json"


def _baseline_files() -> Dict[str, str]:
    """SHA-256 of every WIDER-only checkpoint file and root-level .keras file."""
    files = [p for d in (config.CORRECTED_CHECKPOINT_DIR, config.LEGACY_BEST_MODEL_DIR,
                         config.LEGACY_LATEST_MODEL_DIR) if d.is_dir()
             for p in d.rglob("*") if p.is_file()]
    files += list(config.PROJECT_ROOT.glob("*.keras"))
    return {
        str(p.relative_to(config.PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
    }


def cmd_snapshot(args) -> None:
    files = _baseline_files()
    if SNAPSHOT.exists() and not args.force:
        sys.exit(f"{SNAPSHOT} already exists; use --force to replace it.")
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(files, indent=2))
    print(f"Recorded {len(files)} files")
    for name in files:
        print(f"  {name}")


def cmd_checkpoints(args) -> None:
    if not SNAPSHOT.is_file():
        sys.exit("No snapshot. Run: python -m tools.verify snapshot")
    before = json.loads(SNAPSHOT.read_text())
    after = _baseline_files()
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    if changed:
        sys.exit("CHANGED: " + ", ".join(changed))
    print(f"UNCHANGED: {len(before)} files")


def cmd_loader(args) -> None:
    from src.data.dataset_loader import get_source_dataset
    from src.models.face_detector import batch_encode_targets

    for split in ("train", "val_wider", "val_aflw"):
        data = get_source_dataset("combined", split, args.subset)
        data.epoch = 1
        images, targets = next(iter(data.build(
            batch_size=args.batch_size, augment=split == "train", shuffle=split == "train"
        )))
        images, targets = images.numpy(), targets.numpy()
        grid = batch_encode_targets(targets[..., 1:5])
        assert images.shape[1:] == (config.INPUT_SIZE, config.INPUT_SIZE, 3), images.shape
        assert targets.shape[2] == 5, targets.shape
        assert grid.shape[1:] == (config.GRID_SIZE, config.GRID_SIZE, 5), grid.shape
        assert np.isfinite(images).all() and np.isfinite(targets).all() and np.isfinite(grid).all()
        assert images.min() >= 0.0 and images.max() <= 1.0
        print(f"{split}: images {images.shape}, targets {targets.shape}, grid {grid.shape}, "
              f"all finite; sources {data.source_counts()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_snapshot)
    sub.add_parser("checkpoints").set_defaults(func=cmd_checkpoints)
    load = sub.add_parser("loader")
    load.add_argument("--batch-size", type=int, default=2)
    load.add_argument("--subset", type=int, default=None)
    load.set_defaults(func=cmd_loader)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
