# CASIA-WebFace RecordIO validation

Use `python -m src.recognition.dataset --validate-all` from the repository root
to inspect every indexed record, verify its RecordIO header and metadata
identity ranges, and decode every image. Add `--report PATH` to save the JSON
report. This command never starts training and does not extract the archive.

## Record layout and label source

Each record is stored as a four-byte MXNet RecordIO magic value, a little
endian uint32 payload length, a 24-byte `IRHeader` (`flag`, float label, id,
id2), then payload and up to three alignment bytes. The `train.idx` row maps a
RecordIO key directly to a byte offset. The `id` field is checked against that
key. MXNet's `pack`/`unpack` source documents that `flag > 0` means the label is
a float array stored at the beginning of payload; the supplied archive uses
flag 2 for identity range metadata. [MXNet RecordIO source](https://github.com/apache/mxnet/blob/master/python/mxnet/recordio.py)

In the supplied archive, key 0 contains the range of identity metadata keys.
The next 10,572 records store each identity's half-open image-key range. Image
records are keys 1 through 490,623; their scalar `IRHeader.label` is the
training identity. The validator checks that ranges are contiguous and every
image label agrees with its range.

`train.lst` rows have fields `flag, source path, identity, ...`; there is no
record key column. Its row order is not the RecordIO order: a full comparison
found 479,183 label mismatches across the 490,623 image records. The reader
therefore parses it for diagnostics only and never assigns an identity from a
list row. The record header and metadata ranges provide the validated label
mapping.

## Commands

```bash
.venv-1/bin/python -m src.recognition.dataset --samples 32
.venv-1/bin/python -m src.recognition.dataset --samples 32 --show
.venv-1/bin/python -m src.recognition.dataset --validate-all \
  --report /tmp/webface-validation.json
.venv-1/bin/python -m unittest discover -s tests -p 'test_recognition_dataset.py' -v
```

The supplied files report 501,196 indexed records, 490,623 labeled image
records, 10,573 unlabeled metadata records, and 10,572 identities. The image
distribution is 2–802 images per identity (mean about 46.41). A full decode
pass is intentionally explicit because it reads all image payloads.
