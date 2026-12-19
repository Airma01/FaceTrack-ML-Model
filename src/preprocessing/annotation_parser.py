"""
WIDER FACE Annotation Parser
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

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