# FaceTrack-ML-Model

Custom TensorFlow/Keras face detector trained from scratch on WIDER FACE.

## Data and box conventions

WIDER annotations are parsed as `[x, y, width, height]` pixels, clipped to the
image, and scaled independently in x and y when the image is resized to 320 x
320. Targets and predictions use that resized-image coordinate system. Grid
targets encode center offsets relative to their 10 × 10 cell and encode size
as `log(pixel_size / 320)`; decoding applies the inverse transform and clips
boxes to the 320 × 320 image.

The model outputs `(batch, 10, 10, 5)`: one objectness logit and four box values
per cell. Because there is one prediction slot per cell, only one face can be
represented by a cell. On collision, the largest-area face wins; collision
drops are counted in training diagnostics and evaluation reports. Multiple
anchors or prediction slots per cell are the smallest architecture extension
that would represent these faces, but are not part of the current model.
Annotation lists are no longer truncated to `MAX_FACES_PER_IMAGE`; that
configuration value is a minimum padding size.

## Commands

```bash
python main.py prepare --subset 200
python -m src.training.train --epochs 30 --batch-size 2 --subset 200
python -m src.evaluation.evaluate
```

Corrected training writes checkpoints under `checkpoints/corrected/` and
corrected history under `results/training_history/corrected_*`. Existing
checkpoints and history are left intact. Corrected evaluation reports and
visualizations are written under `results/evaluation/corrected/`. Continue a
corrected run with:

```bash
python -m src.training.train --epochs 30 --batch-size 2 --subset 200 --resume
```

`--epochs` is the desired total epoch count when resuming. Evaluation prefers
corrected checkpoints and falls back to the original checkpoint directories.
The evaluation report includes confidence-ranked AP from all post-NMS
detections; the configured confidence threshold affects the operating-point
precision/recall/F1 and saved visualizations, not AP.

## Face recognition

Recognition is implemented independently in `src/recognition/` with TensorFlow,
a custom randomly initialized residual CNN, and ArcFace. It reads the local
CASIA-WebFace RecordIO data lazily. The training/validation split is
image-disjoint and retains identities in both sets; it is not an
identity-disjoint generalization estimate. LFW, CFP, AgeDB, CALFW, and CPLFW
are reserved for verification evaluation.

Validate the RecordIO index, headers, identity ranges, and every image without
starting training:

```bash
.venv-1/bin/python -m src.recognition.dataset --validate-all \
  --report /tmp/webface-validation.json
```

The existing detector supplies bounding boxes but no five-point landmarks.
`src/recognition/detection_adapter.py` safely crops those boxes and resizes
them for recognition; this is not landmark alignment. See
[`docs/recognition/README.md`](docs/recognition/README.md) for model, ArcFace,
training/resume, benchmark evaluation, inference, security, and integration
details. Synthetic tests verify execution only and do not establish
real-world recognition accuracy.
