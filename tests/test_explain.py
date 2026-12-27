"""Phase 8 Grad-CAM helpers (DEC-013)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from leafscan.explain import (
    cam_leaf_share,
    check_not_field,
    grad_cam,
    leaf_mask,
    model_view,
    overlay,
    overlay_filename,
    rank_similarity,
    sample_test_rows,
    slug,
    target_layer,
)
from leafscan.inference import IMAGENET_MEAN, IMAGENET_STD
from leafscan.model import create_model


def toy_model() -> nn.Sequential:
    """Class 0 = mean brightness (channel 0), class 1 = minus mean brightness (fixed weights)."""
    conv = nn.Conv2d(3, 2, kernel_size=1, bias=False)
    head = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0] = 1.0
        head.weight.copy_(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
    return nn.Sequential(conv, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), head)


def test_target_layer_found_or_refused() -> None:
    model = create_model("efficientnet_b0", 38, pretrained=False)
    assert isinstance(target_layer(model, "conv_head"), nn.Conv2d)
    assert target_layer(model, "blocks.6") is model.blocks[6]
    with pytest.raises(KeyError, match="not found"):
        target_layer(model, "layer4")


def test_grad_cam_peaks_where_the_evidence_is() -> None:
    model = toy_model()
    x = torch.zeros(1, 3, 32, 32)
    x[:, :, 4:12, 20:28] = 1.0  # bright patch, top right
    cam = grad_cam(model, target_layer(model, "1"), x, [0])[0]
    assert cam.shape == (32, 32)
    i, j = np.unravel_index(cam.argmax(), cam.shape)
    assert 4 <= i < 12 and 20 <= j < 28
    assert cam[24:, :8].max() == pytest.approx(0.0, abs=1e-6)  # nothing where there is no evidence


def test_grad_cam_shape_and_range_on_efficientnet() -> None:
    torch.manual_seed(0)
    model = create_model("efficientnet_b0", 38, pretrained=False)
    cams = grad_cam(model, target_layer(model, "bn2"), torch.randn(1, 3, 64, 64), [3, 17])
    assert cams.shape == (2, 64, 64) and cams.dtype == np.float32
    assert cams.min() >= 0.0 and cams.max() <= 1.0 + 1e-6
    with pytest.raises(ValueError, match="one image"):
        grad_cam(model, target_layer(model, "bn2"), torch.randn(2, 3, 64, 64), [0])


def test_overlay_is_rgb_uint8() -> None:
    rgb = np.full((16, 16, 3), 128, dtype=np.uint8)
    out = overlay(rgb, np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16), alpha=0.5)
    assert out.shape == (16, 16, 3) and out.dtype == np.uint8


def test_model_view_uses_shared_preprocess(tmp_path: Path) -> None:
    """The drawn image is exactly the image the model saw (QR-04: one preprocessing path)."""
    rng = np.random.default_rng(0)
    path = tmp_path / "leaf.png"
    Image.fromarray(rng.integers(0, 256, (300, 200, 3), dtype=np.uint8)).save(path)
    rgb, x = model_view(path, 64)
    assert rgb.shape == (64, 64, 3) and tuple(x.shape) == (1, 3, 64, 64)
    back = (x[0].numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN) * 255.0
    assert np.abs(back - rgb).max() < 1e-3


def test_field_photo_refused(tmp_path: Path) -> None:
    field = tmp_path / "data" / "field_samples"
    with pytest.raises(ValueError, match="DEC-013"):
        check_not_field(field / "field_01.jpg", field)
    check_not_field(tmp_path / "data" / "raw" / "Apple___healthy" / "a.jpg", field)


def rows(n_right: int, n_wrong: int) -> list[dict[str, str]]:
    right = [{"path": f"r{i}", "label": "A", "predicted": "A"} for i in range(n_right)]
    wrong = [{"path": f"w{i}", "label": "A", "predicted": "B"} for i in range(n_wrong)]
    return right + wrong


def test_sampling_is_seeded_and_groups_are_honest() -> None:
    data = rows(50, 5)
    n = {"random": 6, "correct": 4, "wrong": 8}
    a, b = sample_test_rows(data, n, seed=42), sample_test_rows(data, n, seed=42)
    assert a == b
    assert all(r["label"] == r["predicted"] for r in a["correct"])
    assert len(a["wrong"]) == 5 and all(r["label"] != r["predicted"] for r in a["wrong"])
    assert len(a["random"]) == 6
    other = sample_test_rows(data, {**n, "random": 2}, seed=42)
    assert other["wrong"] == a["wrong"] and other["correct"] == a["correct"]
    assert sample_test_rows(data, n, seed=7)["correct"] != a["correct"]


def test_filename_has_true_pred_conf_and_safe_chars() -> None:
    row = {"label": "Pepper,_bell___Bacterial_spot", "predicted": "Tomato___Early_blight"}
    name = overlay_filename("wrong", 3, row, 0.8445)
    assert (
        name == "wrong_03__true-Pepper_bell-Bacterial_spot__pred-Tomato-Early_blight__conf-0.84.png"
    )
    assert slug("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot") == (
        "Corn_maize-Cercospora_leaf_spot_Gray_leaf_spot"
    )


def synthetic_leaf() -> tuple[np.ndarray, np.ndarray]:
    """Grey background, green disk with a dark lesion inside, and one small green speck."""
    yy, xx = np.mgrid[:120, :120]
    disk = (yy - 60) ** 2 + (xx - 60) ** 2 < 35**2
    rgb = np.full((120, 120, 3), 150, dtype=np.uint8)
    rgb[disk] = (40, 140, 40)
    rgb[(yy - 60) ** 2 + (xx - 55) ** 2 < 8**2] = (
        140,
        140,
        135,
    )  # lesion close to background colour
    rgb[5:7, 100:102] = (40, 140, 40)  # 2x2 speck: removed by the opening
    return rgb, disk


def test_leaf_mask_keeps_lesions_drops_specks() -> None:
    rgb, disk = synthetic_leaf()
    mask = leaf_mask(rgb, color_distance=40, border_px=6)
    assert mask.dtype == bool
    assert mask[60, 55]  # lesion inside the leaf counts as leaf (holes filled)
    assert not mask[5:7, 100:102].any()
    assert (mask == disk).mean() > 0.98
    assert not leaf_mask(np.full((50, 50, 3), 150, np.uint8), 40, 6).any()  # no leaf at all


def test_cam_leaf_share_bounds() -> None:
    _, disk = synthetic_leaf()
    assert cam_leaf_share(np.ones(disk.shape), disk) == pytest.approx(disk.mean())
    assert cam_leaf_share(disk.astype(float), disk) == pytest.approx(1.0)
    assert np.isnan(cam_leaf_share(np.zeros(disk.shape), disk))


def test_rank_similarity() -> None:
    a = np.arange(100, dtype=float).reshape(10, 10)
    assert rank_similarity(a, a * 3 + 1) == pytest.approx(1.0)
    assert rank_similarity(a, -a) == pytest.approx(-1.0)
