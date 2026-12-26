# Face recognition system

This module is independent of the WIDER/AFLW face detector. It uses the
project's installed TensorFlow runtime and starts every recognition model from
random initialization. No pretrained face weights or downloaded dataset are
used. The verification `.bin` files are kept out of training.

## Architecture

`dataset.py` seeks into `train.rec` using `train.idx` and takes the identity
from column 3 of each `train.lst` row. In this supplied WebFace package,
column 1 is a zero-valued RecordIO header label, not an index. List rows map by
order to positive sequential RecordIO keys; the embedded key is checked. The
index also contains one key 0 and 7,046 additional unlabeled records. The
reader reports these as unlabeled instead of assigning an identity. Images
are read lazily, converted to RGB, resized to 112 × 112, and scaled to
`[-1, 1]`. Training can add horizontal flips and mild brightness/contrast
changes. Evaluation and inference use deterministic preprocessing.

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

## Dataset inspection

From the repository root:

```bash
.venv-1/bin/python -m src.recognition.dataset --samples 32
.venv-1/bin/python -m src.recognition.dataset --samples 32 --show
```

This reports indexed/labeled/unlabeled counts, unique identities, images per
identity (minimum, maximum, mean), sample decode count, RGB dimensions, and
sample labels. The full decode count checks every labeled image and is
intentionally opt-in because it reads nearly half a million records:

```bash
.venv-1/bin/python -m src.recognition.dataset --samples 32 --validate-all
```

The initial inspection of the supplied files found 501,196 index entries,
494,149 list-labeled images, 10,572 identities, and 32/32 valid sampled
images at 112 × 112 RGB. Labeled-image counts range from 2 to 804 per
identity, with a mean of about 46.74. A full valid-image count requires
`--validate-all`.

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
registry lifetime; the registry records the checkpoint path and refuses a
mismatch. Choose the threshold using a held-out verification set for the
target camera and population; the default is a starting point, not a validated
operating threshold.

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

The RecordIO reader is a small reader for this package's observed layout and
does not depend on MXNet, which is unsuitable for Python 3.14. The installed
environment is Python 3.14.4 with TensorFlow 2.22.0 and CPU-only execution;
GPU and mixed-precision paths are implemented but cannot be validated on this
machine. Training expects aligned face crops like the supplied WebFace data;
run face detection and alignment before using arbitrary photos. Performance,
threshold, and attendance suitability remain unestablished until full training
and real benchmark evaluation are complete.
