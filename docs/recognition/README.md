# Face recognition system

This module is independent of the WIDER/AFLW face detector. It uses the
project's installed TensorFlow runtime and starts every recognition model from
random initialization. No pretrained face weights or downloaded dataset are
used. The verification `.bin` files are kept out of training.

## Architecture

`dataset.py` seeks into `train.rec` using `train.idx`. It reads the identity
from each image's RecordIO header and checks the embedded ID. In this supplied
WebFace package, each record starts with magic and payload length, then the
24-byte `IRHeader`, payload, and up to three alignment bytes. Key 0 holds the
identity metadata key range; 10,572 `flag=2` records hold image-key ranges per
identity. The `.lst` first column is a flag, its second is a source path, and
its third is a label, but it has no RecordIO key column and is not in RecordIO
order. Its ordinal label comparison has 479,183 mismatches, so `.lst` is used
only for validation diagnostics and never to assign labels. The reader checks
record lengths, key IDs, metadata ranges, and labels. It reads images lazily,
converts them to RGB, resizes to 112 × 112, and scales to `[-1, 1]`. Training
can add horizontal flips and mild brightness/contrast changes. Evaluation and
inference use deterministic preprocessing. The RecordIO layout follows MXNet's
documented `pack`/`unpack` implementation: [MXNet RecordIO source](https://github.com/apache/mxnet/blob/master/python/mxnet/recordio.py).

`model.py` contains a configurable residual CNN with convolution, batch
normalization, PReLU, downsampling, global average pooling, and a dense
embedding. Its output is L2-normalized (512 dimensions by default). All
parameters use random initializers. `arcface.py` normalizes the embedding and
class weights, computes cosine similarities, replaces the target cosine with
`cos(theta + margin)`, and scales the logits. The defaults are margin 0.5
radians and scale 64.

The training/validation split is image-disjoint and stratified by identity.
Every identity with at least two examples appears in both sets; singleton
identities stay in training. This supports the closed-set ArcFace classifier.
It does not measure identity-disjoint generalization. LFW, CFP, AgeDB, CALFW,
and CPLFW are used only by the separate verification evaluator.

`identity_split()` is also available for identity-disjoint experiments, but
the training CLI uses `image_split()` because unseen validation identities
cannot be scored by the closed-set ArcFace classifier.

## Dataset inspection

From the repository root:

```bash
.venv-1/bin/python -m src.recognition.dataset --samples 32
.venv-1/bin/python -m src.recognition.dataset --samples 32 --show
.venv-1/bin/python -m src.recognition.dataset --validate-all \
  --report /tmp/webface-validation.json
```

This reports indexed/labeled/unlabeled counts, unique identities, images per
identity (minimum, maximum, mean), sample decode count, RGB dimensions, and
sample labels. The full decode count checks every labeled image and is
intentionally opt-in because it reads nearly half a million records:

```bash
.venv-1/bin/python -m src.recognition.dataset --samples 32 --validate-all
```

Header and identity-range validation of the supplied files found 501,196
indexed records: 490,623 labeled images and 10,573 unlabeled metadata records.
There are 10,572 identities, with 2–802 images each (mean 46.41). Eight
sampled images decoded at 112 × 112 RGB during the latest check. The full
image-decode report is produced by `--validate-all`.

## Training

The complete dataset is the default; the CLI has no silent subset option. The
training command writes unique run directories and refuses to overwrite an
existing run. `latest/` stores recoverable checkpoints; `best/` stores the
checkpoint with the lowest validation loss. Checkpoints include the embedding
model, ArcFace class weights, AdamW state, epoch, and early-stopping state.
History and hardware details are written in the run directory.

```bash
.venv-1/bin/python -m src.recognition.train \
  --dataset datasets/original/faces_webface_112x112 \
  --epochs 30 --batch-size 64 --learning-rate 0.001 \
  --embedding-dim 512 --workers 4 --device auto
```

Resume a run using its same run name and checkpoint directory:

```bash
.venv-1/bin/python -m src.recognition.train \
  --run-name run-YYYYMMDD-HHMMSS --resume latest
```

The default model uses widths 32/64/128/256 and one residual block per
downsampling stage; use `--width` and four `--blocks` values to change its
size/depth. ArcFace has one 512 × 10,572 class-weight matrix (about
21.7 MB in float32); AdamW adds optimizer state, so the classifier is not the
main memory cost. Batch activations dominate. The default batch size is 64;
reduce it explicitly if a GPU runs out of memory. Mixed precision is enabled
only when requested and a GPU is detected.

Suggested starting points:

| Purpose | Device | Batch | Width | Epochs |
| --- | --- | ---: | ---: | ---: |
| CPU smoke run | CPU | 2–4 | 0.125 | 1 |
| GPU smoke run | GPU | 16–32 | 0.25 | 1 |
| Full local run | GPU preferred | 32–64 | 0.5 | 30 |

The current machine reports an Intel i5-8365U, 8 logical CPUs, 14 GiB RAM,
TensorFlow 2.22.0, and no CUDA GPU. A full 494k-image, multi-epoch run on this
CPU is likely to take a long time; measure one epoch before committing to a
full run. These commands do not automatically start training.

## Verification evaluation

The reader follows the InsightFace `.bin` layout: two little-endian int32
image dimensions, then pairs of int32-length-prefixed encoded images followed
by a one-byte same/different flag. Evaluation embeds each image, calculates
cosine similarity, selects thresholds on other folds, and reports 10-fold
accuracy, ROC FAR/TAR arrays, and TAR at FAR 0.001 and 0.01.

```bash
.venv-1/bin/python -m src.recognition.evaluate \
  --checkpoint checkpoints/recognition/RUN/best \
  --dataset datasets/original/faces_webface_112x112 \
  --output results/recognition/RUN
```

The checkpoint must be trained before these benchmark values are meaningful.
No recognition accuracy is claimed by the implementation or synthetic smoke
tests. Reports are written to JSON and CSV.

## Inference and registration

Compare two aligned face crops (the detector/cropper remains a separate
component):

```bash
.venv-1/bin/python -m src.recognition.inference \
  --image1 path/to/face1.jpg --image2 path/to/face2.jpg \
  --checkpoint checkpoints/recognition/RUN/best --threshold 0.4
```

`FaceRecognizer.embed_path` returns a normalized embedding. `IdentityRegistry`
stores multiple references per identity in an atomic local JSON file, rejects
near-exact duplicate references, and returns unknown when the best cosine
score is below its configurable threshold. Use the same checkpoint for the
registry lifetime; it checks both checkpoint path and checkpoint-file
fingerprint. The JSON contains plaintext biometric embeddings; production
storage needs encryption, access control, retention policy, and audit logging.
Choose the threshold using a held-out verification set for the
target camera and population; the default is a starting point, not a validated
operating threshold.

## Detector integration

`DetectionRecognitionPipeline` in `src.recognition.detection_adapter` consumes
the existing detector's original-image `[x, y, width, height, confidence]`
boxes, clips them to the frame, rejects small/invalid crops, preprocesses RGB
112 × 112 inputs, and passes embeddings to the registry. The current detector
does not produce five-point landmarks. This adapter uses **bounding-box crop
and resize**, not landmark alignment, so it is an integration boundary for
experiments rather than a production-aligned face-recognition system.

## Tests

```bash
.venv-1/bin/python -m unittest discover -s tests -p 'test_recognition_dataset.py' -v
.venv-1/bin/python -m unittest discover -s tests/recognition -v
```

The tests use small synthetic RecordIO and benchmark fixtures. The end-to-end
test performs one tiny CPU epoch and checks checkpoint restore, inference,
cosine matching, and unknown rejection. It does not train on CASIA-WebFace or
report benchmark accuracy.

## Compatibility and limitations

The RecordIO reader implements the observed MXNet-compatible layout directly
and does not depend on MXNet, which is unsuitable for Python 3.14. The installed
environment is Python 3.14.4 with TensorFlow 2.22.0 and CPU-only execution;
GPU mixed-precision execution is not supported on this machine and remains
untested. Training expects aligned face crops like the supplied WebFace data;
run face detection and proper landmark alignment before using arbitrary photos.
Performance,
threshold, and attendance suitability remain unestablished until full training
and real benchmark evaluation are complete.
