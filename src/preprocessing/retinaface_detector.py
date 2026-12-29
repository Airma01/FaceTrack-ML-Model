"""Optional PyTorch RetinaFace adapter with no automatic model downloads.

The adapter follows the public ``biubug6/Pytorch_Retinaface`` model interface
and is isolated from TensorFlow. Upstream source code is MIT licensed; the
repository does not state a clear license for its released pretrained weights.
Therefore checkpoint loading requires an explicit, verified weight-license
reference supplied by the caller. Do not set that reference until the actual
checkpoint's terms have been independently checked.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence
import copy
import hashlib
import importlib
import sys

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceDetection:
    """One RetinaFace prediction in source-image coordinates."""

    box: np.ndarray  # x1, y1, x2, y2
    landmarks: np.ndarray  # left eye, right eye, nose, left mouth, right mouth
    confidence: float


class RetinaFaceBackend(Protocol):
    def detect(self, image_rgb: np.ndarray) -> Sequence[FaceDetection]: ...


class RetinaFaceDetector:
    """Validated detector facade that can wrap PyTorch or a future ONNX backend."""

    def __init__(self, backend: RetinaFaceBackend, confidence_threshold: float = 0.5):
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if not callable(getattr(backend, "detect", None)):
            raise TypeError("backend must provide detect(image_rgb)")
        self.backend = backend
        self.confidence_threshold = float(confidence_threshold)
        self.backend_name = type(backend).__name__
        self.weights_license_reference = None

    def detect(self, image_rgb) -> list[FaceDetection]:
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] < 1 or image.shape[1] < 1:
            raise ValueError("Expected a non-empty HxWx3 RGB image")
        if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
            raise ValueError("Image must contain finite numeric pixel values")
        height, width = image.shape[:2]
        result = []
        for prediction in self.backend.detect(np.ascontiguousarray(np.clip(image, 0, 255).astype(np.uint8))):
            try:
                box = np.asarray(prediction.box, dtype=np.float32).reshape(4)
                landmarks = np.asarray(prediction.landmarks, dtype=np.float32).reshape(5, 2)
                confidence = float(prediction.confidence)
            except (AttributeError, TypeError, ValueError):
                continue
            if not np.isfinite(box).all() or not np.isfinite(landmarks).all() or not np.isfinite(confidence):
                continue
            if confidence < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = box
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)
            if x2 <= x1 or y2 <= y1:
                continue
            result.append(FaceDetection(np.asarray([x1, y1, x2, y2], np.float32), landmarks, confidence))
        return result

    @classmethod
    def from_pytorch_checkpoint(
        cls,
        repository_root: str | Path,
        checkpoint_path: str | Path,
        *,
        weights_license_verified: bool = False,
        weights_license_reference: str | None = None,
        expected_sha256: str | None = None,
        allow_legacy_pickle: bool = False,
        network: str = "resnet50",
        confidence_threshold: float = 0.5,
        device: str = "cpu",
    ):
        """Load a local checkpoint from an existing Pytorch_Retinaface checkout.

        This method never downloads code or weights. Caller must first verify
        the checkpoint's own license; source-code licensing does not establish
        permission for the weights. Legacy PyTorch pickle loading is refused
        unless explicitly enabled with a matching expected SHA-256. Pickle
        deserialization can execute code, so enable it only for the exact,
        independently verified checkpoint whose provenance you trust.
        """
        repo = Path(repository_root).expanduser().resolve()
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        if not weights_license_verified or not weights_license_reference:
            raise ValueError("Refusing to load RetinaFace weights without a verified license reference")
        if allow_legacy_pickle and not expected_sha256:
            raise ValueError("Legacy pickle loading requires an expected SHA-256")
        if network not in ("resnet50", "mobile0.25"):
            raise ValueError("network must be 'resnet50' or 'mobile0.25'")
        if not (repo / "models" / "retinaface.py").is_file():
            raise FileNotFoundError(f"Expected a Pytorch_Retinaface checkout at {repo}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"RetinaFace checkpoint not found: {checkpoint}")
        if expected_sha256 is not None:
            expected = expected_sha256.strip().lower()
            if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
                raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")
            digest = hashlib.sha256()
            with checkpoint.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
            if actual != expected:
                raise ValueError(f"RetinaFace checkpoint SHA-256 mismatch: expected {expected}, got {actual}")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch RetinaFace is optional; install torch in the chosen inference environment") from exc
        sys.path.insert(0, str(repo))
        try:
            cfg_module = importlib.import_module("data")
            model_module = importlib.import_module("models.retinaface")
            cfg = copy.deepcopy(cfg_module.cfg_re50 if network == "resnet50" else cfg_module.cfg_mnet)
            # The upstream constructor otherwise loads an unrelated ImageNet
            # MobileNet initializer from ./weights before this detector file.
            cfg["pretrain"] = False
            model = model_module.RetinaFace(cfg=cfg, phase="test")
            payload = torch.load(
                str(checkpoint), map_location="cpu", weights_only=not allow_legacy_pickle
            )
            state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
            if not isinstance(state, dict):
                raise ValueError("Unsupported RetinaFace checkpoint format")
            state = {(key[7:] if key.startswith("module.") else key): value for key, value in state.items()}
            model.load_state_dict(state, strict=True)
            model.to(torch.device(device)).eval()
            backend = _PytorchRetinaFaceBackend(model, cfg, torch, device)
        except Exception:
            # Avoid leaving the external checkout in import search state.
            sys.path.remove(str(repo))
            raise
        sys.path.remove(str(repo))
        detector = cls(backend, confidence_threshold)
        detector.backend_name = f"pytorch-retinaface-{network}"
        detector.weights_license_reference = weights_license_reference
        return detector


class _PytorchRetinaFaceBackend:
    """Decoder for the upstream RetinaFace model's box and landmark heads."""

    def __init__(self, model, cfg, torch, device):
        self.model, self.cfg, self.torch, self.device = model, cfg, torch, device
        self.prior_box = importlib.import_module("layers.functions.prior_box").PriorBox
        box_utils = importlib.import_module("utils.box_utils")
        self.decode, self.decode_landm = box_utils.decode, box_utils.decode_landm
        self.nms = importlib.import_module("utils.nms.py_cpu_nms").py_cpu_nms

    def detect(self, image_rgb: np.ndarray) -> list[FaceDetection]:
        torch = self.torch
        rgb = np.asarray(image_rgb)
        bgr = np.ascontiguousarray(rgb[..., ::-1].astype(np.float32))
        height, width = bgr.shape[:2]
        scale_factor = min(1.0, 1600.0 / max(height, width), 1200.0 / min(height, width))
        if scale_factor != 1.0:
            bgr = cv2.resize(bgr, (max(1, int(width * scale_factor)), max(1, int(height * scale_factor))))
        image_size = (bgr.shape[0], bgr.shape[1])
        scale = torch.tensor([bgr.shape[1], bgr.shape[0]] * 2, dtype=torch.float32, device=self.device)
        scale_landm = torch.tensor([bgr.shape[1], bgr.shape[0]] * 5, dtype=torch.float32, device=self.device)
        tensor = torch.from_numpy((bgr - np.asarray([104, 117, 123], np.float32)).transpose(2, 0, 1)[None]).to(self.device)
        with torch.inference_mode():
            loc, conf, landms = self.model(tensor)
            priors = self.prior_box(self.cfg, image_size=image_size).forward().to(self.device)
            boxes = self.decode(loc.squeeze(0), priors, self.cfg["variance"]) * scale
            points = self.decode_landm(landms.squeeze(0), priors, self.cfg["variance"]) * scale_landm
            scores = conf.squeeze(0)[:, 1].cpu().numpy()
            boxes = boxes.cpu().numpy()
            points = points.cpu().numpy().reshape((-1, 5, 2))
        candidates = np.flatnonzero(scores >= 0.02)
        if not len(candidates):
            return []
        candidates = candidates[np.argsort(scores[candidates])[::-1][:5000]]
        packed = np.column_stack((boxes[candidates], scores[candidates])).astype(np.float32)
        keep = self.nms(packed, self.cfg.get("nms_threshold", 0.4))[:750]
        detections = []
        inverse_scale = 1.0 / scale_factor
        for index in candidates[np.asarray(keep, dtype=np.int64)]:
            detections.append(FaceDetection(
                (boxes[index] * inverse_scale).astype(np.float32),
                (points[index] * inverse_scale).astype(np.float32),
                float(scores[index]),
            ))
        return detections
