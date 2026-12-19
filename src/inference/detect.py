"""
Single-image and multi-image face detection inference.

Usage:
    python -m src.inference.detect --image path/to/photo.jpg
    python -m src.inference.detect --image-dir path/to/folder --conf 0.35
    python -m src.inference.detect --image photo.jpg --checkpoint checkpoints/corrected/best_model/best.keras
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf

import config
from src.models.face_detector import (
    decode_predictions,
    nms,
)
from src.losses.detection_loss import DetectionLoss
from src.preprocessing.image_preprocessor import letterbox_image, normalize_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("detect")


def load_model(checkpoint: Optional[Path] = None) -> tf.keras.Model:
    """Load a trained checkpoint, preferring corrected paths."""
    candidates: List[Path] = []
    if checkpoint is not None:
        candidates.append(checkpoint)
    candidates.extend(
        [
            config.BEST_MODEL_DIR / "best.keras",
            config.LATEST_MODEL_DIR / "latest.keras",
            config.LEGACY_BEST_MODEL_DIR / "best.keras",
            config.LEGACY_LATEST_MODEL_DIR / "latest.keras",
        ]
    )
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            "No checkpoint found. Train the model first or pass --checkpoint PATH"
        )
    custom = {"DetectionLoss": DetectionLoss}
    model = tf.keras.models.load_model(str(path), custom_objects=custom, compile=False)
    logger.info("Loaded model: %s", path)
    return model


def preprocess_image(
    image_bgr: np.ndarray,
    use_letterbox: bool = True,
) -> Tuple[np.ndarray, dict]:
    """
    Prepare a BGR OpenCV image for the network.

    Returns:
        batch tensor (1, H, W, 3) float32 in [0, 1]
        meta dict with scale / padding info for mapping boxes back
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if use_letterbox:
        resized, meta = letterbox_image(rgb, config.INPUT_SIZE)
    else:
        h, w = rgb.shape[:2]
        resized = cv2.resize(rgb, (config.INPUT_SIZE, config.INPUT_SIZE))
        meta = {
            "scale": 1.0,
            "pad_left": 0,
            "pad_top": 0,
            "orig_w": w,
            "orig_h": h,
            "letterbox": False,
        }
    normalized = normalize_image(resized)
    batch = np.expand_dims(normalized.astype(np.float32), axis=0)
    return batch, meta


def map_boxes_to_original(
    boxes: np.ndarray,
    meta: dict,
) -> np.ndarray:
    """Map boxes from network input coordinates back to original image size."""
    if boxes.size == 0:
        return boxes
    out = boxes.copy()
    if meta.get("letterbox", True):
        pad_left = meta["pad_left"]
        pad_top = meta["pad_top"]
        scale = meta["scale"]
        out[:, 0] = (out[:, 0] - pad_left) / scale
        out[:, 1] = (out[:, 1] - pad_top) / scale
        out[:, 2] = out[:, 2] / scale
        out[:, 3] = out[:, 3] / scale
    else:
        sx = meta["orig_w"] / config.INPUT_SIZE
        sy = meta["orig_h"] / config.INPUT_SIZE
        out[:, 0] *= sx
        out[:, 1] *= sy
        out[:, 2] *= sx
        out[:, 3] *= sy
    ow, oh = meta["orig_w"], meta["orig_h"]
    x1 = np.clip(out[:, 0], 0, ow)
    y1 = np.clip(out[:, 1], 0, oh)
    x2 = np.clip(out[:, 0] + out[:, 2], 0, ow)
    y2 = np.clip(out[:, 1] + out[:, 3], 0, oh)
    out[:, 0] = x1
    out[:, 1] = y1
    out[:, 2] = np.maximum(0, x2 - x1)
    out[:, 3] = np.maximum(0, y2 - y1)
    return out


def draw_boxes(
    image_bgr: np.ndarray,
    boxes: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw [x, y, w, h, conf] boxes on a BGR image."""
    vis = image_bgr.copy()
    for box in boxes:
        x, y, bw, bh, conf = box
        x1, y1 = int(round(x)), int(round(y))
        x2, y2 = int(round(x + bw)), int(round(y + bh))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{conf:.2f}"
        cv2.putText(
            vis,
            label,
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


def detect_image(
    model: tf.keras.Model,
    image_path: Path,
    conf_threshold: float = config.CONFIDENCE_THRESHOLD,
    nms_threshold: float = config.NMS_IOU_THRESHOLD,
    use_letterbox: bool = True,
    save_path: Optional[Path] = None,
) -> np.ndarray:
    """
    Run detection on one image file.
    Returns boxes in original image coordinates: (N, 5) [x, y, w, h, conf].
    """
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    batch, meta = preprocess_image(image_bgr, use_letterbox=use_letterbox)
    preds = model.predict(batch, verbose=0)
    decoded = decode_predictions(preds, conf_threshold=conf_threshold)[0]
    boxes_net = nms(decoded, iou_threshold=nms_threshold)
    boxes = map_boxes_to_original(boxes_net, meta)

    if save_path is not None:
        vis = draw_boxes(image_bgr, boxes)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), vis)
        logger.info("Saved visualization → %s (%d faces)", save_path, len(boxes))

    return boxes


def detect_directory(
    model: tf.keras.Model,
    image_dir: Path,
    conf_threshold: float = config.CONFIDENCE_THRESHOLD,
    nms_threshold: float = config.NMS_IOU_THRESHOLD,
    use_letterbox: bool = True,
    output_dir: Optional[Path] = None,
) -> List[Tuple[Path, np.ndarray]]:
    """Run detection on all images in a directory."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in extensions
    )
    if not paths:
        logger.warning("No images found in %s", image_dir)
        return []

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    results: List[Tuple[Path, np.ndarray]] = []
    for path in paths:
        save = (output_dir / f"{path.stem}_det{path.suffix}") if output_dir else None
        try:
            boxes = detect_image(
                model,
                path,
                conf_threshold=conf_threshold,
                nms_threshold=nms_threshold,
                use_letterbox=use_letterbox,
                save_path=save,
            )
            results.append((path, boxes))
            logger.info("%s → %d faces", path.name, len(boxes))
        except Exception as exc:
            logger.error("Failed on %s: %s", path, exc)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="FaceTrack image inference")
    parser.add_argument("--image", type=Path, default=None, help="Single image path")
    parser.add_argument(
        "--image-dir", type=Path, default=None, help="Directory of images"
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=config.CONFIDENCE_THRESHOLD)
    parser.add_argument("--nms", type=float, default=config.NMS_IOU_THRESHOLD)
    parser.add_argument(
        "--no-letterbox",
        action="store_true",
        help="Stretch resize instead of aspect-ratio-preserving letterbox",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (file for --image, directory for --image-dir)",
    )
    args = parser.parse_args()

    if args.image is None and args.image_dir is None:
        parser.error("Provide --image or --image-dir")

    model = load_model(args.checkpoint)
    use_letterbox = not args.no_letterbox

    if args.image is not None:
        out = args.output
        if out is None:
            out = Path("results") / "inference" / f"{args.image.stem}_det.jpg"
        boxes = detect_image(
            model,
            args.image,
            conf_threshold=args.conf,
            nms_threshold=args.nms,
            use_letterbox=use_letterbox,
            save_path=out,
        )
        print(f"Detected {len(boxes)} face(s) in {args.image}")
        for i, b in enumerate(boxes):
            print(
                f"  [{i}] x={b[0]:.1f} y={b[1]:.1f} w={b[2]:.1f} h={b[3]:.1f} conf={b[4]:.3f}"
            )

    if args.image_dir is not None:
        out_dir = args.output or (Path("results") / "inference")
        results = detect_directory(
            model,
            args.image_dir,
            conf_threshold=args.conf,
            nms_threshold=args.nms,
            use_letterbox=use_letterbox,
            output_dir=out_dir,
        )
        print(f"Processed {len(results)} images → {out_dir}")


if __name__ == "__main__":
    main()