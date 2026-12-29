"""Compatibility shim for the inference package.

Python resolves ``src.recognition.inference`` to the package directory; this
module remains for tools that inspect the historical single-file layout.
"""

from src.recognition.inference_legacy import FaceRecognizer, main, resolve_checkpoint

__all__ = ["FaceRecognizer", "main", "resolve_checkpoint"]

if __name__ == "__main__":
    main()
