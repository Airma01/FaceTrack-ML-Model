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
a randomly initialized bottleneck IResNet50 by default, and ArcFace. The
existing lightweight residual model remains available for legacy checkpoints
and `--backbone legacy`. An optional RetinaFace alignment path provides
five-point aligned inputs without changing the existing custom detector. It
reads the local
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
them for recognition; this is not landmark alignment. The optional RetinaFace
adapter lives in `src/preprocessing/retinaface_detector.py` and uses no
automatically downloaded weights. See
[`docs/recognition/README.md`](docs/recognition/README.md) for model, ArcFace,
training/resume, benchmark evaluation, inference, security, and integration
details. Synthetic tests verify execution only and do not establish
real-world recognition accuracy.

## Recognition V2: CelebA identity training

`src/recognition_v2/` is a separate, from-scratch TensorFlow implementation. It
uses a small residual CNN with a 512-value L2-normalized embedding and an
ArcFace margin head. The detector and the older recognition code are separate.

### Dataset structure

The preparation command expects the CelebA image directory and the official
`identity_CelebA.txt` file, whose rows are `image_filename identity_id`. It
does not use `list_attr_celeba.csv` as identity labels. Current checkout files
are under `datasets/original/celebA/`; the images are nested at
`img_align_celeba/img_align_celeba/`, and `identity_CelebA.txt` is in the
dataset root. If the supplied image directory is an ancestor of the actual
JPEG directory, preparation resolves it by matching annotation filenames. It
still verifies every selected image and excludes missing/corrupt files.

### Local setup and preparation

Install dependencies in the project's virtual environment (TensorFlow 2.16+
and Pillow are required), then inspect available compute:

```bash
nproc
grep MemTotal /proc/meminfo
python -c 'import tensorflow as tf; print("GPUs", tf.config.list_physical_devices("GPU"))'
```

Prepare exactly 15,000 valid images with a fixed seed and identity-disjoint
splits (12,000 train, 1,500 validation, 1,500 test):

```bash
python -m src.recognition_v2.data \
  --images datasets/original/celebA/img_align_celeba \
  --identity-file datasets/original/celebA/identity_CelebA.txt \
  --output datasets/processed/celeba_recognition_v2 \
  --target-images 15000 --seed 42
```

The command writes `train.csv`, `validation.csv`, `test.csv`, and
`dataset_report.json`. Every record contains the image filename, original
identity, and a zero-based label local to that split. Labels are consistent
within each split; held-out labels do not refer to training classifier classes.
The preparer selects an identity-disjoint subset sized to fit each split quota,
rejects identity overlap, and chooses exactly the requested total only when
all split capacity and per-identity constraints are met. The
pipeline decodes to RGB, resizes to 112×112, scales values to [-1, 1],
parallelizes decode, batches, and prefetches. `--cache` enables an in-memory
TensorFlow cache and is off by default. Do not enable it for all 50K images
unless measured RAM headroom is sufficient.

### Smoke test and training

After manifests exist, run the full training workflow (random initialization,
no pretrained weights; 30 epochs maximum with validation-based early stopping):

```bash
python -m src.recognition_v2.train \
  --train-manifest datasets/processed/celeba_recognition_v2/train.csv \
  --validation-manifest datasets/processed/celeba_recognition_v2/validation.csv \
  --test-manifest datasets/processed/celeba_recognition_v2/test.csv \
  --image-root datasets/original/celebA/img_align_celeba/img_align_celeba \
  --output checkpoints/recognition_v2 --run-name celeba-15k \
  --batch-size 16 --epochs 30 --seed 42
```

`--resume` restores the latest checkpoint for that run; `--epochs` is the
desired total epoch count. Checkpoints, history, TensorBoard events, best-model
validation results, optional held-out test results, and a loadable
`face_embedding.keras` export go under
`checkpoints/recognition_v2/<run-name>/`. Test accuracy uses the verification
threshold calibrated on validation identities, not the test identities.
Use `tensorboard --logdir checkpoints/recognition_v2` to inspect logs.

Training loss and accuracy are ArcFace identity-classification metrics over
training identities. Validation loss and accuracy are pairwise verification
metrics over held-out identities; the validation loss drives checkpoint
selection, early stopping, and learning-rate reduction. Validation pair
sampling is seeded, balanced between same and different identity pairs, and
stratified across held-out identities. Each epoch records a validation
calibrated threshold and balanced accuracy in `history.json`; tune the pair
budget with `--pairs-per-identity`. The test split is never used for threshold
calibration.

### Inference

`FaceRecognizerV2` loads either a TensorFlow checkpoint prefix or the exported
`.keras` embedding model. Pass RGB float images in the same [-1, 1] range and
112×112 format used by the pipeline:

```python
from src.recognition_v2.inference import FaceRecognizerV2

recognizer = FaceRecognizerV2(
    "checkpoints/recognition_v2/celeba-15k/face_embedding.keras"
)
embedding = recognizer.embed(face_rgb_batch)  # shape: (batch, 512)
result = recognizer.verify(face_a, face_b, threshold=0.4)
```

The cosine threshold is configurable and needs calibration for the intended
data. A random initialization or one-epoch smoke run is not production-ready.

### Google Colab

Use the same modules and commands in Colab. Mount Drive or upload the data,
then supply its actual image and annotation paths through `--images`,
`--identity-file`, and `--output`; supply manifest and image paths to the
training CLI. Checkpoint and history locations are selected with `--output`
and `--run-name`, so no `/content` path is embedded in the implementation.

### Recognition V2 tests

```bash
python -m unittest tests.recognition.test_recognition_v2 -v
```
