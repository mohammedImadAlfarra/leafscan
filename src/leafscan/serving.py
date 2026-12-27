"""Torch-free inference for the demo and the API (Phase 10, DEC-017).

Predictions come from the approved fp32 ONNX file (DEC-016). The heat map comes from a second ONNX
file with the same weights that also returns the ``bn2`` feature map. In EfficientNet-B0 only global
average pooling and one linear layer follow ``bn2``, so Grad-CAM has a closed form:
    y_c = sum_k w_ck * mean_ij(A_k[i, j]) + b_c   =>   d y_c / d A_k[i, j] = w_ck / (h * w)
and the map needs no gradients, only A and row c of the classifier weights.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from leafscan.inference import preprocess, softmax
from leafscan.integrity import ChecksumError, checksum_path, sha256_bytes

INPUT, OUTPUT, FEATURES = "input", "logits", "features"


def onnx_session(path: Path, threads: int | None = None) -> ort.InferenceSession:
    """CPU session after the checksum check (ONNX twin of QR-07); ``threads=None`` = default."""
    if not checksum_path(path).exists():
        raise ChecksumError(f"no checksum file for {path.name}")
    if sha256_bytes(path) != checksum_path(path).read_text().split()[0]:
        raise ChecksumError(f"{path} does not match its .sha256")
    return cpu_session(path, threads)


def cpu_session(path: Path, threads: int | None = None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    if threads is not None:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def onnx_logits(session: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    out: np.ndarray = session.run([OUTPUT], {INPUT: x.astype(np.float32, copy=False)})[0]
    return out


def class_activation_map(features: np.ndarray, class_weights: np.ndarray) -> np.ndarray:
    """Grad-CAM of one class from ``features`` (K, h, w) and its classifier row (K,).

    ReLU(sum_k w_k / (h * w) * A_k), then min-max scaled to [0, 1] (pytorch-grad-cam scales
    twice, so its 1e-7 epsilon cancels out and the result is the same).
    A class with no positive evidence anywhere gives an all-zero map.
    """
    if features.ndim != 3 or class_weights.shape != (features.shape[0],):
        raise ValueError(f"shapes do not match: {features.shape} and {class_weights.shape}")
    alpha = class_weights / (features.shape[1] * features.shape[2])
    cam = np.maximum(np.tensordot(alpha, features, axes=1), 0.0)
    cam = cam - cam.min()
    peak = cam.max()
    return np.asarray(cam / peak if peak > 0 else cam, dtype=np.float32)


def heatmap_overlay(img: Image.Image, cam: np.ndarray, image_weight: float) -> Image.Image:
    """The low-resolution map, enlarged bilinearly and blended (jet colours) over the image."""
    rgb = img.convert("RGB")
    big = Image.fromarray(cam.astype(np.float32)).resize(rgb.size, Image.Resampling.BILINEAR)
    v = np.clip(np.asarray(big), 0.0, 1.0)[..., None]
    jet = np.clip(1.5 - np.abs(4.0 * v - np.array([3.0, 2.0, 1.0])), 0.0, 1.0)
    mixed = image_weight * np.asarray(rgb) / 255.0 + (1.0 - image_weight) * jet
    return Image.fromarray(np.rint(mixed * 255.0).astype(np.uint8))


@dataclass(frozen=True)
class Prediction:
    label: str
    prob: float  # calibrated: softmax(logits / T), T fitted on validation (DEC-014)


class LeafScan:
    """Loads the serving files once; every file must match the SHA-256 in the committed manifest."""

    def __init__(
        self, manifest_path: Path, root: Path = Path("."), threads: int | None = None
    ) -> None:
        m: dict[str, Any] = json.loads(manifest_path.read_text())
        self.manifest = m
        self.classes: list[str] = m["classes"]
        self.image_size: int = m["image_size"]
        self.temperature: float = m["temperature"]
        self.version: str = m["model_version"]
        paths = {}
        for name, entry in m["files"].items():
            paths[name] = root / entry["path"]
            if sha256_bytes(paths[name]) != entry["sha256"]:
                raise ChecksumError(f"{paths[name]} does not match {manifest_path}")
        self._predict = cpu_session(paths["predict"], threads)
        self._explain = cpu_session(paths["explain"], threads)
        self._weights: np.ndarray = np.load(paths["cam_weights"], allow_pickle=False)

    def prepare(self, img: Image.Image) -> np.ndarray:
        """The shared preprocessing (QR-04) plus the batch axis."""
        return preprocess(img, self.image_size)[None]

    def predict(self, x: np.ndarray, top_k: int) -> tuple[list[Prediction], float]:
        """Top-k classes with calibrated confidence, and the model time in milliseconds."""
        t0 = time.perf_counter()
        logits = onnx_logits(self._predict, x)
        ms = (time.perf_counter() - t0) * 1000.0
        probs = softmax(logits, self.temperature)[0]
        order = np.argsort(-probs, kind="stable")[:top_k]
        return [Prediction(self.classes[i], float(probs[i])) for i in order], ms

    def cam(self, x: np.ndarray, label: str) -> np.ndarray:
        """Heat map (h, w) in [0, 1] for ``label``."""
        features: np.ndarray = self._explain.run([FEATURES], {INPUT: x})[0]
        return class_activation_map(features[0], self._weights[self.classes.index(label)])
