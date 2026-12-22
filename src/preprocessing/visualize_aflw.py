"""
Draw landmark-derived AFLW2000 boxes for checking by eye. Read-only on the dataset.

    python -m src.preprocessing.visualize_aflw --samples 24
    python -m src.preprocessing.visualize_aflw --samples 24 --show
    python -m src.preprocessing.visualize_aflw --no-landmarks

Samples are spread over pose (from Pose_Para) and lighting (mean brightness).
Green: training box. Red: tight landmark box. Dots: landmarks. The boxes are
approximations derived from landmarks, not ground-truth face boxes.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.io import loadmat

import config
from src.preprocessing.annotation_parser import find_aflw_pairs, parse_aflw_annotation


def _describe(image_path: Path, mat_path: Path) -> Tuple[float, float, float, float]:
    """(|yaw|, |pitch|, |roll|) in degrees and mean brightness."""
    try:
        pose = np.degrees(np.abs(loadmat(str(mat_path))["Pose_Para"][0][:3]))
        pitch, yaw, roll = (float(v) for v in pose)
    except Exception:
        pitch = yaw = roll = float("nan")
    small = cv2.imread(str(image_path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    return yaw, pitch, roll, float("nan") if small is None else float(small.mean())


def select_samples(pairs: List[Tuple[Path, Path]], count: int) -> List[Tuple[str, Path, Path]]:
    """Take turns between pose and lighting groups until `count` are chosen."""
    rng = random.Random(config.SEED)
    info = {img: _describe(img, mat) for img, mat in pairs}
    levels = sorted(v[3] for v in info.values() if np.isfinite(v[3]))
    dark, bright = (np.percentile(levels, [10, 90]) if levels else (0, 255))
    tests = {
        "frontal": lambda y, p, r, b: y < 15 and p < 20,
        "side": lambda y, p, r, b: 30 <= y < 60,
        "profile": lambda y, p, r, b: y >= 60,
        "tilted": lambda y, p, r, b: p >= 30 or r >= 25,
        "dark": lambda y, p, r, b: b <= dark,
        "bright": lambda y, p, r, b: b >= bright,
    }
    groups: Dict[str, List[Tuple[Path, Path]]] = {
        name: [pair for pair in pairs if test(*info[pair[0]])]
        for name, test in tests.items()
    }
    groups["other"] = list(pairs)
    for members in groups.values():
        rng.shuffle(members)

    chosen: Dict[Path, Tuple[str, Path, Path]] = {}
    target = min(count, len(pairs))
    while len(chosen) < target:
        for name, members in groups.items():
            while members and members[-1][0] in chosen:
                members.pop()
            if members and len(chosen) < target:
                img, mat = members.pop()
                chosen[img] = (name, img, mat)
    return list(chosen.values())


def draw(image_path: Path, mat_path: Path, landmarks: bool = True):
    """Return (annotated BGR image or None, message)."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None, "unreadable image"
    h, w = img.shape[:2]
    box, key = parse_aflw_annotation(mat_path, w, h, config.AFLW_BOX_MARGINS)
    if box is None:
        return None, key
    tight, _ = parse_aflw_annotation(mat_path, w, h, (0, 0, 0, 0))
    if landmarks:
        for px, py in np.asarray(loadmat(str(mat_path))[key])[:2].T:
            if px >= 0 and py >= 0:
                cv2.circle(img, (int(px), int(py)), 2, (255, 200, 0), -1)
    for b, color in ((tight, (0, 0, 255)), (box, (0, 255, 0))):
        if b is not None:
            cv2.rectangle(img, (int(b.x), int(b.y)),
                          (int(b.x + b.w), int(b.y + b.h)), color, 2)
    cv2.putText(img, f"{key} {box.w:.0f}x{box.h:.0f}", (5, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return img, key


def visualize(samples: int = 24, landmarks: bool = True, show: bool = False) -> Path:
    pairs, _ = find_aflw_pairs(config.AFLW_ROOT)
    out = config.RESULTS_DIR / "aflw_box_check"
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for group, image_path, mat_path in select_samples(pairs, samples):
        img, message = draw(image_path, mat_path, landmarks)
        if img is None:
            print(f"{mat_path.name}: {message}")
            continue
        path = out / f"{group}_{image_path.name}"
        cv2.imwrite(str(path), img)
        saved.append(path)
    print(f"Saved {len(saved)} images to {out}")
    if len(saved) < 20:
        print("Fewer than 20 examples: check how many valid pairs you have.")
    if show and saved:
        import matplotlib.pyplot as plt

        cols = 5
        rows = -(-len(saved) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, path in zip(axes.flat, saved):
            ax.imshow(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
            ax.set_title(path.stem, fontsize=8)
        fig.tight_layout()
        plt.show()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--no-landmarks", action="store_true")
    parser.add_argument("--show", action="store_true", help="also open a window")
    args = parser.parse_args()
    visualize(args.samples, not args.no_landmarks, args.show)


if __name__ == "__main__":
    main()
