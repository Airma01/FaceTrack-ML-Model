# WebFace dataset reader

`src/recognition/dataset.py` reads InsightFace's `faces_webface_112x112`
package directly. It loads the small text index and label list, then seeks to
one RecordIO byte offset per requested image. Images stay in `train.rec`; the
reader does not extract the archive or cache the full dataset in RAM.

## Record and identity mapping

For this supplied package, the first `train.lst` column is a RecordIO header
label (zero for the listed images), not an index. The second list column is
the original image path, the third is the integer identity class, and later
columns contain the face box and five landmarks. List rows map by order to
sequential one-based RecordIO keys, which are checked against the embedded
record key. The reader reports indexed keys with no list row as unlabeled;
the supplied index has more entries than the list. Never use a list row
number as a byte offset.

## Preprocessing and batching

`preprocess_image` converts to RGB, resizes to 112 × 112, and returns float32
pixels in `[-1, 1]`. Evaluation uses only these deterministic operations.
Training can additionally flip horizontally and apply mild brightness and
contrast variation. `make_tf_dataset` yields `(image, identity)` batches in
TensorFlow NHWC format, with optional deterministic shuffling and prefetching.
The training/validation helper is identity-disjoint: all images for selected
validation identities are excluded from training. LFW, CFP and AgeDB `.bin`
files are not included in this training dataset reader.

## Commands

From the repository root:

```bash
python -m src.recognition.dataset --samples 32
python -m src.recognition.dataset --samples 32 --show
python -m unittest discover -s tests -p 'test_recognition_dataset.py'
```

The first command reports indexed record and identity counts, a sample decode
count, sample sizes/channels, and sample labels. The second displays a labeled
face grid. To inspect a different directory, add `--root PATH`.

No dependency was added. The reader uses Pillow and NumPy, both already listed
in `requirements.txt`. It avoids MXNet, whose 1.9.1 release is incompatible
with Python 3.14.
