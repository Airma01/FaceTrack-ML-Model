"""
Real-time face detection using webcam
Usage:
    python -m src.inference.webcam
    python -m src.inference.webcam --conf 0.4 --checkpoint checkpoints/corrected/best_model/best.keras
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

import config
from src.models.face_detector import (
    build_face_detector,
    decode_predictions,
    nms,
)
from src.losses.detection_loss import DetectionLoss


def load_model(checkpoint: Path | None = None) -> tf.keras.Model:
    candidates = []
    if checkpoint is not None:
        candidates.append(checkpoint)
    candidates.extend([
        config.BEST_MODEL_DIR / "best.keras",
        config.LATEST_MODEL_DIR / "latest.keras",
        config.LEGACY_BEST_MODEL_DIR / "best.keras",
        config.LEGACY_LATEST_MODEL_DIR / "latest.keras",
    ])

    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            "No checkpoint found. Train the model first or pass --checkpoint"
        )

    custom = {"DetectionLoss": DetectionLoss}
    model = tf.keras.models.load_model(str(path), custom_objects=custom, compile=False)
    print(f"Loaded model: {path}")
    return model


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Resize + normalize a BGR OpenCV frame → (1, 320, 320, 3)"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (config.INPUT_SIZE, config.INPUT_SIZE))
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)


def draw_boxes(frame: np.ndarray, boxes: np.ndarray, color=(0, 255, 0)):
    """Draw [x, y, w, h, conf] boxes on the original frame (any size)."""
    h, w = frame.shape[:2]
    scale_x = w / config.INPUT_SIZE
    scale_y = h / config.INPUT_SIZE

    for box in boxes:
        x, y, bw, bh, conf = box
        x1 = int(x * scale_x)
        y1 = int(y * scale_y)
        x2 = int((x + bw) * scale_x)
        y2 = int((y + bh) * scale_y)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{conf:.2f}"
        cv2.putText(
            frame, label, (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )
    return frame


def main():
    parser = argparse.ArgumentParser(description="Webcam face detection")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Confidence threshold")
    parser.add_argument("--nms", type=float, default=0.45,
                        help="NMS IoU threshold")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (0 = default)")
    args = parser.parse_args()

    model = load_model(args.checkpoint)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")

    print("Webcam started. Press 'q' to quit.")
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Inference
        inp = preprocess_frame(frame)
        preds = model.predict(inp, verbose=0)
        decoded = decode_predictions(preds, conf_threshold=args.conf)[0]
        boxes = nms(decoded, iou_threshold=args.nms)

        # Draw
        frame = draw_boxes(frame, boxes)

        # FPS
        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-6)
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.1f}  Faces: {len(boxes)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("FaceTrack - Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed.")


if __name__ == "__main__":
    main()