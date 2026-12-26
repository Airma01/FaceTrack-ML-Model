# Repository audit

Audit scope: recognition implementation, TensorFlow environment, RecordIO
files, detector entry points, documentation, tests, and Git tracking. The
detection model, detector architecture, training code, checkpoints, and results
were not changed. One missing shared inference-preprocessing helper was added
because it prevented `src.inference.detect` from importing.

## Findings before fixes

| Area | Finding | Planned change |
| --- | --- | --- |
| Training | Mixed loss scaling was called after leaving `GradientTape`, so the scaled loss was not part of the recorded graph. Missing gradients were silently filtered. | Scale inside the tape, support current and legacy TensorFlow loss-scale APIs, and fail on disconnected trainable variables. |
| RecordIO | The reader assigned `.lst` row N to RecordIO key N. Full header checks show that ordinal labels disagree with RecordIO labels for many records. | Read identity labels and keys from RecordIO headers; verify index offsets, aligned boundaries, and metadata ranges. |
| `.lst` | First field is the RecordIO flag, second is source path, third is identity. It has 494,149 rows, while only 490,623 index records are image records. It has no usable record key column. | Parse rows for diagnostics only; do not use row order to label records. |
| RecordIO layout | Each indexed entry is magic, uint32 payload length, 24-byte `IRHeader`, payload, and up to three alignment bytes. Key is `IRHeader.id`. `flag=2` records contain two-float identity ranges rather than JPEG images. | Validate stored length against the next indexed offset and skip metadata records as images. |
| Model/training | CNN and ArcFace are TensorFlow implementations; the training split is image-disjoint. Mixed precision is only selected for an available GPU. | Preserve TensorFlow; add gradient/API tests and clear split docs. |
| Detector boundary | Existing detector returns boxes in original image coordinates. It does not provide five-point landmarks. | Add a separate crop/embedding adapter; label it box crop, not landmark alignment. |
| Git | `.gitignore` has an older misspelled WebFace path. Root `best (1).keras`, processed annotation JSON, bytecode, and AFLW `.mexw64` binaries are tracked despite ignore intent. | Correct ignore rules and remove generated artifacts from the index only, keeping local files. Preserve detector source and model code. |
| Tests/docs | No integration test existed. Dataset docs asserted row-order mapping; README covered detection only. | Update docs, add validation/integration tests, and run existing detection tests. |

## Final audit status

- Record labels now come from validated image headers, not `.lst` row order.
- Full archive scan: 490,623 image records valid; 0 image decode failures,
  duplicate keys, invalid offsets/boundaries, embedded-key mismatches, or
  identity-range errors. 10,573 metadata records and 10,572 identities.
- Mixed loss scaling is tape-recorded for Keras 3 and legacy TensorFlow APIs;
  disconnected gradients raise. Float32 and legacy scaling tests pass. The
  GPU-only mixed-precision test is skipped because this host has no GPU.
- A box-crop adapter and the missing letterbox helper are covered by tests.
  No landmark alignment is claimed.
- The full repository unittest suite passed. One GPU test is skipped.
- `git rm --cached` staged tracking removals for generated/dataset artifacts;
  the user files remain on disk. Nothing was committed or pushed.

## Compatibility and risk

The active `.venv-1` is Python 3.14.4 with TensorFlow 2.22.0 CPU and no
CUDA-visible GPU. PyTorch and pytest are absent. The implementation will use
TensorFlow and stdlib `unittest`; no package install or Python switch is
needed. The model's GPU mixed-precision path cannot be exercised here.

Detection changes are limited to a new adapter module and tests. Existing
detection code, checkpoints, and result files will remain on disk. Git-index
cleanup is staged only as local index changes and will not be committed or
pushed. Box-only crops are not landmark aligned and must not be treated as a
production biometric integration.

## Verified RecordIO facts

For this local archive, all 501,196 index keys have unique keys and valid
magic. The embedded ID agrees with the index key. Record boundaries follow the
stored length plus 0–3 alignment bytes. Key 0 contains the identity-record
range; keys 490,624–501,195 describe 10,572 identity image ranges. The indexed
image keys are 1–490,623. Identity labels are in each image's RecordIO header
and are cross-checkable against these range records. The `.lst` row order does
not provide a safe key mapping and will not be used as one.
