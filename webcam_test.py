#!/usr/bin/env python3
"""
webcam_test.py – Real-time face detection with the trained FaceTrack model.

Usage (from project root):
    python webcam_test.py
    python webcam_test.py --checkpoint checkpoints/best_model/best.keras
    python webcam_test.py --conf 0.35 --nms 0.45 --camera 0
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Limit TensorFlow GPU memory growth (avoids grabbing all VRAM)
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf

# Make sure the project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.models.face_detector import decode_predictions, nms
from src.losses.detection_loss import DetectionLoss


def configure_gpu_memory():
    """Prevent TensorFlow from allocating all GPU memory at once."""
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # already initialized


def load_checkpoint(checkpoint: Path | None = None) -> tf.keras.Model:
    """
    Load the trained .keras model.
    Priority:
      1. Explicit --checkpoint argument
      2. checkpoints/best_model/best.keras          (legacy path you mentioned)
      3. checkpoints/corrected/best_model/best.keras
      4. other fallback locations from config
    """
    candidates: list[Path] = []
    if checkpoint is not None:
        candidates.append(checkpoint)

    # Your stated path first
    candidates.append(PROJECT_ROOT / "checkpoints" / "best_model" / "best.keras")
    # Corrected training path
    candidates.append(config.BEST_MODEL_DIR / "best.keras")
    candidates.append(config.LATEST_MODEL_DIR / "latest.keras")
    candidates.append(config.LEGACY_BEST_MODEL_DIR / "best.keras")
    candidates.append(config.LEGACY_LATEST_MODEL_DIR / "latest.keras")

    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        searched = "\n  ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            "No trained checkpoint found.\n"
            "Searched:\n  " + searched + "\n\n"
            "Train the model first or pass --checkpoint /path/to/best.keras"
        )

    custom_objects = {"DetectionLoss": DetectionLoss}
    model = tf.keras.models.load_model(
        str(path), custom_objects=custom_objects, compile=False
    )
    print(f"[INFO] Loaded checkpoint: {path}")
    return model


def preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Exact preprocessing used during training:
      BGR → RGB, resize to 320×320, float32 / 255.0, add batch dim.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (config.INPUT_SIZE, config.INPUT_SIZE),
                         interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)


def draw_detections(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """
    boxes: (N, 5) in 320×320 coordinate system [x, y, w, h, conf]
    Scale them to the original frame size and draw.
    """
    h, w = frame.shape[:2]
    scale_x = w / config.INPUT_SIZE
    scale_y = h / config.INPUT_SIZE

    for box in boxes:
        x, y, bw, bh, conf = box
        x1 = int(round(x * scale_x))
        y1 = int(round(y * scale_y))
        x2 = int(round((x + bw) * scale_x))
        y2 = int(round((y + bh) * scale_y))

        # Clamp to frame
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 255, 0), -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time FaceTrack webcam test")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Path to .keras checkpoint")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Confidence threshold (default 0.35)")
    parser.add_argument("--nms", type=float, default=0.45,
                        help="NMS IoU threshold (default 0.45)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera device index (default 0)")
    parser.add_argument("--width", type=int, default=640,
                        help="Preferred capture width")
    parser.add_argument("--height", type=int, default=480,
                        help="Preferred capture height")
    args = parser.parse_args()

    configure_gpu_memory()

    try:
        model = load_checkpoint(args.checkpoint)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    # Warm-up (first prediction is slower)
    dummy = np.zeros((1, config.INPUT_SIZE, config.INPUT_SIZE, 3), dtype=np.float32)
    _ = model.predict(dummy, verbose=0)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {args.camera}. "
              "Try --camera 1 or check permissions / other apps using the webcam.",
              file=sys.stderr)
        sys.exit(1)

    # Optional preferred resolution (driver may ignore)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    print("[INFO] Webcam started. Press 'q' (or Esc) to quit.")
    prev_t = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame – camera disconnected?")
                break

            # Inference
            inp = preprocess_frame(frame)
            preds = model.predict(inp, verbose=0)          # (1, 10, 10, 5)
            decoded = decode_predictions(preds, conf_threshold=args.conf)[0]
            boxes = nms(decoded, iou_threshold=args.nms)

            # Visualize
            frame = draw_detections(frame, boxes)

            # FPS
            now = time.perf_counter()
            fps = 1.0 / (now - prev_t + 1e-8)
            prev_t = now
            cv2.putText(frame, f"FPS: {fps:.1f}  |  Faces: {len(boxes)}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("FaceTrack – Webcam Test", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # q or Esc
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Webcam closed.")


if __name__ == "__main__":
    main()