"""Grad-CAM explanations for the PyTorch C3 model (Phase 8).

Grad-CAM: for a class c and a convolutional feature map A (K channels, h x w),
    alpha_k = mean over (i, j) of d y_c / d A_k[i, j]        (how much channel k pushes class c)
    L_c     = ReLU( sum_k alpha_k * A_k )                     (h x w map, upsampled to the image)
The target layer is named in ``configs/explain.yaml``; images come only from the test split, through
the shared ``inference.preprocess`` (QR-04). Field photos are refused (DEC-013).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy import ndimage, stats
from torch import nn

from leafscan.inference import IMAGENET_MEAN, IMAGENET_STD, preprocess

GROUPS = ("random", "correct", "wrong")


def target_layer(model: nn.Module, name: str) -> nn.Module:
    """Module named ``name`` (dotted path, e.g. ``bn2`` or ``blocks.6``); fails loudly if absent."""
    modules = dict(model.named_modules())
    if name not in modules:
        raise KeyError(f"target layer {name!r} not found in {type(model).__name__}")
    layer: nn.Module = modules[name]
    return layer


def grad_cam(
    model: nn.Module, layer: nn.Module, x: torch.Tensor, classes: Sequence[int]
) -> np.ndarray:
    """Grad-CAM maps for one preprocessed image ``x`` (1, 3, H, W), one map per class index.

    Returns float32 (len(classes), H, W) in [0, 1] (each map min-max scaled by the library).
    """
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"expected one image (1, 3, H, W), got {tuple(x.shape)}")
    model.eval()
    with GradCAM(model=model, target_layers=[layer]) as cam:
        maps = [cam(input_tensor=x, targets=[ClassifierOutputTarget(int(c))])[0] for c in classes]
    return np.stack(maps).astype(np.float32)


class LowResGradCAM(GradCAM):  # type: ignore[misc]
    """The same Grad-CAM, returned at the feature-map size (before the library's resizing)."""

    def get_target_width_height(self, input_tensor: torch.Tensor) -> tuple[int, int]:
        h, w = self.activations_and_grads.activations[0].shape[-2:]
        return int(w), int(h)


def grad_cam_lowres(
    model: nn.Module, layer: nn.Module, x: torch.Tensor, class_index: int
) -> np.ndarray:
    """Reference for the torch-free CAM (DEC-017): normalized map (h, w), before resizing."""
    model.eval()
    with LowResGradCAM(model=model, target_layers=[layer]) as cam:
        out: np.ndarray = cam(input_tensor=x, targets=[ClassifierOutputTarget(class_index)])[0]
    return out


def overlay(rgb_uint8: np.ndarray, cam_map: np.ndarray, alpha: float) -> np.ndarray:
    """Heat map on top of the image the model saw: uint8 (H, W, 3); ``alpha`` = image weight."""
    rgb = rgb_uint8.astype(np.float32) / 255.0
    out: np.ndarray = show_cam_on_image(rgb, cam_map, use_rgb=True, image_weight=alpha)
    return out


def model_view(path: Path, image_size: int) -> tuple[np.ndarray, torch.Tensor]:
    """The model input from ``inference.preprocess`` and the RGB image rebuilt from that input.

    The drawn image is un-normalized from the tensor itself, so it is exactly what the model saw.
    """
    with Image.open(path) as img:
        chw = preprocess(img, image_size)
    hwc = chw.transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    rgb = np.clip(np.rint(hwc * 255.0), 0, 255).astype(np.uint8)
    return rgb, torch.from_numpy(chw[None])


def check_not_field(path: Path, field_dir: Path) -> None:
    """DEC-013: field photos are never explained, drawn or published."""
    if field_dir.resolve() in path.resolve().parents:
        raise ValueError(
            f"{path} is a field photo: Grad-CAM figures use test images only (DEC-013)"
        )


def sample_test_rows(
    rows: Sequence[dict[str, str]], n: dict[str, int], seed: int
) -> dict[str, list[dict[str, str]]]:
    """Seeded, never hand-picked samples from the saved test predictions.

    ``random`` draws from all rows (right or wrong), ``correct`` and ``wrong`` from their subsets.
    Each group has its own generator, so changing one group's size never changes another group.
    """
    pools = {
        "random": list(rows),
        "correct": [r for r in rows if r["label"] == r["predicted"]],
        "wrong": [r for r in rows if r["label"] != r["predicted"]],
    }
    out: dict[str, list[dict[str, str]]] = {}
    for k, group in enumerate(GROUPS):
        rng = random.Random(seed + k)
        out[group] = rng.sample(pools[group], min(n[group], len(pools[group])))
    return out


def slug(name: str) -> str:
    """Class name -> safe file-name part.

    Example: ``Pepper,_bell___Bacterial_spot`` -> ``Pepper_bell-Bacterial_spot``.
    """

    def clean(part: str) -> str:
        out = "".join(ch if ch.isalnum() else "_" for ch in part)
        while "__" in out:
            out = out.replace("__", "_")
        return out.strip("_")

    crop, _, disease = name.partition("___")
    return f"{clean(crop)}-{clean(disease)}"


def overlay_filename(group: str, idx: int, row: dict[str, Any], conf: float) -> str:
    """True label, predicted label and confidence in the file name."""
    return (
        f"{group}_{idx:02d}__true-{slug(row['label'])}__pred-{slug(row['predicted'])}"
        f"__conf-{conf:.2f}.png"
    )


def leaf_mask(rgb_uint8: np.ndarray, color_distance: float, border_px: int) -> np.ndarray:
    """Heuristic leaf / background mask for PlantVillage-style photos (bool (H, W)).

    The background is estimated as the median colour of the image border; pixels farther than
    ``color_distance`` (RGB, 0-255) from it are leaf. Then: opening (drop specks), fill holes
    (lesions inside the leaf), keep the largest region. Fails when the leaf fills the frame.
    """
    x = rgb_uint8.astype(np.float32)
    b = border_px
    border = np.concatenate(
        [
            x[:b].reshape(-1, 3),
            x[-b:].reshape(-1, 3),
            x[:, :b].reshape(-1, 3),
            x[:, -b:].reshape(-1, 3),
        ]
    )
    dist = np.linalg.norm(x - np.median(border, axis=0), axis=2)
    mask = ndimage.binary_fill_holes(ndimage.binary_opening(dist > color_distance, iterations=2))
    labels, n = ndimage.label(mask)
    if n == 0:
        return np.zeros(mask.shape, dtype=bool)
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    out: np.ndarray = labels == int(np.argmax(sizes)) + 1
    return out


def cam_leaf_share(cam_map: np.ndarray, mask: np.ndarray) -> float:
    """Share of the CAM mass that falls on the leaf: sum(cam * mask) / sum(cam).

    A CAM spread evenly over the image scores the leaf area fraction ``mask.mean()``; a CAM that
    ignores the background scores 1.0.
    """
    total = float(cam_map.sum())
    return float((cam_map * mask).sum() / total) if total > 0 else float("nan")


def rank_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of two maps (sanity check: trained vs random-weight model)."""
    rho = stats.spearmanr(a.ravel(), b.ravel()).statistic
    return float(rho)
