import cv2
import numpy as np
import math
import tensorflow as tf
import keras
from keras import initializers

# ============================================================
# 1. Custom initializer (required to load the model)
# ============================================================
@keras.saving.register_keras_serializable(package="src.models.detection_head")
class ObjectnessBiasInitializer(initializers.Initializer):
    def __init__(self, prior=0.01, num_channels=5, **kwargs):
        super().__init__(**kwargs)
        self.prior = prior
        self.num_channels = num_channels

    def __call__(self, shape, dtype=None):
        bias_value = -math.log((1.0 - self.prior) / self.prior)
        if len(shape) == 1 and shape[0] >= 5:
            vals = [0.0] * shape[0]
            vals[4] = bias_value          # objectness channel
            return tf.constant(vals, dtype=dtype or tf.float32)
        return tf.zeros(shape, dtype=dtype or tf.float32)

    def get_config(self):
        return {"prior": self.prior, "num_channels": self.num_channels}


# ============================================================
# 2. Load model
# ============================================================
MODEL_PATH = "best (1).keras"          # change path if needed

model = keras.models.load_model(
    MODEL_PATH,
    custom_objects={"ObjectnessBiasInitializer": ObjectnessBiasInitializer},
    safe_mode=False
)
print("Model loaded successfully!")
print(f"Input shape : {model.input_shape}")
print(f"Output shape: {model.output_shape}")


# ============================================================
# 3. Decoding helpers
# ============================================================
INPUT_SIZE = 320
GRID_SIZE = 10
STRIDE = INPUT_SIZE // GRID_SIZE          # 32

def decode_predictions(preds, conf_threshold=0.35, nms_threshold=0.4):
    """
    preds: (1, 10, 10, 5)  →  [tx, ty, tw, th, objectness]
    Returns list of boxes in original image coordinates: [x1, y1, x2, y2, score]
    """
    preds = preds[0]                      # (10, 10, 5)

    boxes = []
    scores = []

    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            tx, ty, tw, th, obj = preds[gy, gx]

            # objectness
            score = 1.0 / (1.0 + np.exp(-obj))   # sigmoid
            if score < conf_threshold:
                continue

            # center relative to grid cell (sigmoid)
            cx = (gx + 1.0 / (1.0 + np.exp(-tx))) * STRIDE
            cy = (gy + 1.0 / (1.0 + np.exp(-ty))) * STRIDE

            # width / height (exp)
            w = np.exp(tw) * STRIDE
            h = np.exp(th) * STRIDE

            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2

            boxes.append([x1, y1, x2, y2])
            scores.append(score)

    if not boxes:
        return []

    # Simple NMS
    boxes = np.array(boxes)
    scores = np.array(scores)
    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(), scores.tolist(),
        score_threshold=conf_threshold,
        nms_threshold=nms_threshold
    )

    results = []
    if len(indices) > 0:
        for i in indices.flatten():
            results.append([*boxes[i], scores[i]])
    return results


# ============================================================
# 4. Webcam loop
# ============================================================
cap = cv2.VideoCapture(0)          # 0 = default webcam
if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    orig_h, orig_w = frame.shape[:2]

    # Preprocess
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)          # (1, 320, 320, 3)

    # Inference
    preds = model.predict(img, verbose=0)

    # Decode
    detections = decode_predictions(preds, conf_threshold=0.30)

    # Draw boxes (scale back to original resolution)
    scale_x = orig_w / INPUT_SIZE
    scale_y = orig_h / INPUT_SIZE

    for det in detections:
        x1, y1, x2, y2, score = det
        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"Face {score:.2f}"
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Show FPS (simple)
    cv2.imshow("Face Detector - Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()