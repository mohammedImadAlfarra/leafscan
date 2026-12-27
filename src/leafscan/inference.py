"""Inference helpers shared by evaluation, the Gradio app and the API.

``preprocess`` is the ONLY place where an image becomes model input (QR-04).
Created in Phase 4 because the validation/test transform must already use it (DEC-010).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

# Pretrained timm backbones were trained on ImageNet with these statistics (RGB, 0-1 scale).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RESAMPLE = Image.Resampling.BILINEAR


def normalize(hwc_uint8: np.ndarray) -> np.ndarray:
    """uint8 (H, W, 3) RGB -> float32 (3, H, W), scaled to 0-1 and ImageNet-normalized."""
    if hwc_uint8.dtype != np.uint8 or hwc_uint8.ndim != 3 or hwc_uint8.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {hwc_uint8.dtype} {hwc_uint8.shape}")
    x = hwc_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def preprocess(img: Image.Image, image_size: int) -> np.ndarray:
    """Any PIL image -> float32 (3, image_size, image_size), ready for the model.

    Steps: convert to RGB (drops alpha, expands greyscale) -> resize to a square with bilinear
    resampling -> scale and normalize. Add the batch axis with ``x[None]``.
    """
    rgb = img.convert("RGB")
    if rgb.size != (image_size, image_size):
        rgb = rgb.resize((image_size, image_size), RESAMPLE)
    return normalize(np.asarray(rgb, dtype=np.uint8))


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Row-wise softmax of ``logits / temperature`` (max subtracted first for stability)."""
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=1, keepdims=True))
