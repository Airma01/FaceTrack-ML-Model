"""
AFLW2000 checks. Read-only: never modifies the dataset.

    python -m tools.aflw_tools pairs
    python -m tools.aflw_tools keys --limit 5
    python -m tools.aflw_tools keys --all
    python -m tools.aflw_tools visualize --count 24
    python -m tools.aflw_tools stats
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

import cv2
import numpy as np
from scipy.io import loadmat

import config
from src.preprocessing.annotation_parser import find_aflw_pairs, parse_aflw_annotation


def cmd_pairs(args) -> None:
    pairs, missing = find_aflw_pairs(config.AFLW_ROOT)
    print(f"Matched pairs: {len(pairs)}")
    for name, items in missing.items():
        print(f"{name}: {len(items)} {items[:10]}")


def cmd_keys(args) -> None:
    pairs, _ = find_aflw_pairs(config.AFLW_ROOT)
    if not args.all:
        for _, mat in pairs[: args.limit]:
            data = loadmat(str(mat))
            print(mat.name, {k: v.shape for k, v in data.items() if not k.startswith("__")})
        return
    seen: Counter = Counter()
    for _, mat in pairs:
        try:
            data = loadmat(str(mat))
        except Exception as exc:
            seen[(mat.name, f"unreadable: {exc}")] += 1
            continue
        for k, v in data.items():
            if not k.startswith("__"):
                seen[(k, str(v.shape))] += 1
    print(f"Key/shape counts over {len(pairs)} files:")
    for (key, shape), n in sorted(seen.items()):
        print(f"  {key:<16} {shape:<12} {n}")


def cmd_visualize(args) -> None:
    """Green: box used for training. Red: tight landmark box. Dots: landmarks."""
    pairs, _ = find_aflw_pairs(config.AFLW_ROOT)
    pairs = random.Random(config.SEED).sample(pairs, min(args.count, len(pairs)))
    out = config.RESULTS_DIR / "aflw_box_check"
    out.mkdir(parents=True, exist_ok=True)
    for image_path, mat_path in pairs:
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"unreadable image: {image_path.name}")
            continue
        h, w = img.shape[:2]
        box, key = parse_aflw_annotation(mat_path, w, h, config.AFLW_BOX_MARGINS)
        if box is None:
            print(f"{mat_path.name}: {key}")
            continue
        tight, _ = parse_aflw_annotation(mat_path, w, h, (0, 0, 0, 0))
        points = np.asarray(loadmat(str(mat_path))[key])[:2].T
        for px, py in points:
            if px >= 0 and py >= 0:
                cv2.circle(img, (int(px), int(py)), 2, (255, 200, 0), -1)
        for b, color in ((tight, (0, 0, 255)), (box, (0, 255, 0))):
            if b is not None:
                cv2.rectangle(img, (int(b.x), int(b.y)),
                              (int(b.x + b.w), int(b.y + b.h)), color, 2)
        cv2.putText(img, key, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imwrite(str(out / image_path.name), img)
    print(f"Saved images to {out}")


def cmd_stats(args) -> None:
    found = False
    for path in (config.AFLW_STATS_JSON, config.COMBINED_STATS_JSON):
        if path.is_file():
            found = True
            print(f"===== {path} =====")
            print(json.dumps(json.loads(path.read_text()), indent=2))
    if not found:
        print("No statistics yet. Run: python main.py prepare --dataset aflw2000")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pairs").set_defaults(func=cmd_pairs)
    k = sub.add_parser("keys")
    k.add_argument("--limit", type=int, default=5)
    k.add_argument("--all", action="store_true")
    k.set_defaults(func=cmd_keys)
    v = sub.add_parser("visualize")
    v.add_argument("--count", type=int, default=24)
    v.set_defaults(func=cmd_visualize)
    sub.add_parser("stats").set_defaults(func=cmd_stats)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
