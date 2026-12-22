"""
WIDER FACE and AFLW2000-3D Annotation Parsers

Both produce ImageAnnotation objects holding [x, y, w, h] boxes in original
image pixels.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat

logger = logging.getLogger(__name__)


@dataclass
class BoundingBox:
    x: float
    y: float
    w: float
    h: float
    blur: int = 0
    expression: int = 0
    illumination: int = 0
    invalid: int = 0
    occlusion: int = 0
    pose: int = 0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def is_valid(self, img_w: Optional[int] = None, img_h: Optional[int] = None) -> bool:
        if self.invalid != 0:
            return False
        if not all(math.isfinite(value) for value in (self.x, self.y, self.w, self.h)):
            return False
        if self.w <= 0 or self.h <= 0:
            return False
        if img_w is not None and img_h is not None:
            if self.x + self.w <= 0 or self.y + self.h <= 0:
                return False
            if self.x >= img_w or self.y >= img_h:
                return False
        return True

    def clip_to_image(self, img_w: int, img_h: int) -> "BoundingBox":
        x1 = max(0.0, self.x)
        y1 = max(0.0, self.y)
        x2 = min(float(img_w), self.x + self.w)
        y2 = min(float(img_h), self.y + self.h)
        return BoundingBox(
            x=x1, y=y1, w=max(0.0, x2 - x1), h=max(0.0, y2 - y1),
            blur=self.blur, expression=self.expression,
            illumination=self.illumination, invalid=self.invalid,
            occlusion=self.occlusion, pose=self.pose,
        )

    def scale(self, scale_x: float, scale_y: float) -> "BoundingBox":
        return BoundingBox(
            x=self.x * scale_x,
            y=self.y * scale_y,
            w=self.w * scale_x,
            h=self.h * scale_y,
            blur=self.blur, expression=self.expression,
            illumination=self.illumination, invalid=self.invalid,
            occlusion=self.occlusion, pose=self.pose,
        )

    def to_list(self) -> List[float]:
        return [self.x, self.y, self.w, self.h]


@dataclass
class ImageAnnotation:
    image_path: str
    boxes: List[BoundingBox] = field(default_factory=list)
    original_width: Optional[int] = None
    original_height: Optional[int] = None

    @property
    def num_faces(self) -> int:
        return len(self.boxes)


def parse_wider_annotation_file(
    annot_path: Path,
    images_root: Optional[Path] = None,
) -> List[ImageAnnotation]:
    if not annot_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {annot_path}")

    annotations: List[ImageAnnotation] = []
    current: Optional[ImageAnnotation] = None
    expected_boxes = 0
    boxes_read = 0

    with open(annot_path, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if "/" in line and line.lower().endswith((".jpg", ".jpeg", ".png")):
                if current is not None:
                    annotations.append(current)

                if images_root is not None:
                    full_path = images_root / line
                    if not full_path.is_file():
                        current = None
                        expected_boxes = 0
                        boxes_read = 0
                        continue

                current = ImageAnnotation(image_path=line)
                expected_boxes = 0
                boxes_read = 0
                continue

            if current is not None and expected_boxes == 0 and boxes_read == 0:
                try:
                    expected_boxes = int(line)
                    if expected_boxes < 0:
                        expected_boxes = 0
                    continue
                except ValueError:
                    pass

            if current is not None and boxes_read < expected_boxes:
                parts = line.split()
                if len(parts) < 4:
                    boxes_read += 1
                    continue
                try:
                    x, y, w, h = map(float, parts[:4])
                    attrs = [int(p) for p in parts[4:10]]
                    while len(attrs) < 6:
                        attrs.append(0)
                    box = BoundingBox(
                        x=x, y=y, w=w, h=h,
                        blur=attrs[0], expression=attrs[1],
                        illumination=attrs[2], invalid=attrs[3],
                        occlusion=attrs[4], pose=attrs[5],
                    )
                    if box.is_valid():
                        current.boxes.append(box)
                except (ValueError, IndexError):
                    pass
                boxes_read += 1

    if current is not None:
        annotations.append(current)

    logger.info(
        "Parsed %d images from %s (total faces kept: %d)",
        len(annotations),
        annot_path.name,
        sum(a.num_faces for a in annotations),
    )
    return annotations

# ---------------------------------------------------------------------------
# AFLW2000-3D
#
# Box derivation: min/max of the x and y coordinates of the landmarks.
#   pt3d_68 : (3, 68) or (2, 68). Rows 0 and 1 are image pixel x and y (the
#             dataset's Code/main_show_without_BFM.m plots them directly on the
#             image). Row 2 is depth and is ignored.
#   pt2d    : (2, N), fallback only. Invisible points are stored as -1.
#
# Limitations: the landmarks stop at the eyebrows and exclude ears and hair;
# pt3d_68 includes self-occluded points; pt2d covers visible points only; other
# people in an AFLW photo are not annotated.
# ---------------------------------------------------------------------------
AFLW_LANDMARK_KEYS: Tuple[str, ...] = ("pt3d_68", "pt2d")
_MIN_LANDMARKS = {"pt3d_68": 68, "pt2d": 5}
_MIN_FACE_PIXELS = 10.0


def _landmarks_xy(array: np.ndarray, key: str) -> Optional[np.ndarray]:
    """Return usable (N, 2) image points, or None if the array is unusable."""
    points = np.asarray(array)
    if points.ndim != 2 or not np.issubdtype(points.dtype, np.number):
        return None
    points = points.astype(np.float64)
    if points.shape[0] not in (2, 3):  # stored as (N, 2) or (N, 3)
        points = points.T
    if points.shape[0] not in (2, 3):
        return None
    xy = points[:2].T
    keep = np.isfinite(xy).all(axis=1)
    if key == "pt2d":
        keep &= ~np.isclose(xy, -1.0).any(axis=1)
    xy = xy[keep]
    return xy if len(xy) >= _MIN_LANDMARKS[key] else None


def raw_box_from_landmarks(
    xy: np.ndarray, margins: Sequence[float]
) -> Optional[BoundingBox]:
    """Expanded landmark extent before clipping to the image."""
    x1, y1 = xy.min(axis=0)
    x2, y2 = xy.max(axis=0)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    left, top, right, bottom = margins
    return BoundingBox(
        x=float(x1 - left * w),
        y=float(y1 - top * h),
        w=float(w * (1.0 + left + right)),
        h=float(h * (1.0 + top + bottom)),
    )


def box_is_clipped(mat_path: Path, key: str, img_w: int, img_h: int,
                   margins: Sequence[float]) -> bool:
    """True if the expanded box for this file crossed an image edge."""
    xy = _landmarks_xy(loadmat(str(mat_path))[key], key)
    raw = raw_box_from_landmarks(xy, margins)
    return bool(raw.x < 0 or raw.y < 0
                or raw.x + raw.w > img_w or raw.y + raw.h > img_h)


def box_from_landmarks(
    xy: np.ndarray,
    img_w: int,
    img_h: int,
    margins: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
) -> Optional[BoundingBox]:
    """Landmark extent, expanded by (left, top, right, bottom) and clipped."""
    raw = raw_box_from_landmarks(xy, margins)
    if raw is None:
        return None
    clipped = raw.clip_to_image(img_w, img_h)
    if clipped.w < _MIN_FACE_PIXELS or clipped.h < _MIN_FACE_PIXELS:
        return None
    # Landmarks mostly outside the picture indicate a mismatched annotation.
    if clipped.area < 0.5 * raw.area:
        return None
    return clipped


def parse_aflw_annotation(
    mat_path: Path,
    img_w: int,
    img_h: int,
    margins: Sequence[float],
) -> Tuple[Optional[BoundingBox], str]:
    """
    Read one .mat file. Returns (box, landmark_key_used) on success or
    (None, reason) on failure. Never invents a box.
    """
    try:
        data = loadmat(str(mat_path))
    except Exception as exc:  # scipy raises several unrelated types here
        return None, f"unreadable MAT file ({type(exc).__name__}: {exc})"

    problems = []
    for key in AFLW_LANDMARK_KEYS:
        if key not in data:
            continue
        xy = _landmarks_xy(data[key], key)
        if xy is None:
            problems.append(f"{key} has unusable shape/values {np.shape(data[key])}")
            continue
        box = box_from_landmarks(xy, img_w, img_h, margins)
        if box is None:
            problems.append(f"{key} gives a degenerate or out-of-image box")
            continue
        return box, key
    if not problems:
        keys = sorted(k for k in data if not k.startswith("__"))
        problems.append(f"no landmark key; found {keys}")
    return None, "; ".join(problems)


def find_aflw_pairs(root: Path) -> Tuple[List[Tuple[Path, Path]], Dict[str, List[str]]]:
    """Pair .jpg and .mat files by filename stem (top level of root only)."""
    if not root.is_dir():
        raise FileNotFoundError(f"AFLW2000 directory not found: {root}")
    images = {p.stem: p for p in root.iterdir() if p.suffix.lower() in (".jpg", ".jpeg")}
    mats = {p.stem: p for p in root.iterdir() if p.suffix.lower() == ".mat"}
    pairs = [(images[s], mats[s]) for s in sorted(images.keys() & mats.keys())]
    missing = {
        "images_without_mat": sorted(images[s].name for s in images.keys() - mats.keys()),
        "mats_without_image": sorted(mats[s].name for s in mats.keys() - images.keys()),
    }
    return pairs, missing
