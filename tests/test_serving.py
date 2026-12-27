"""Phase 10 torch-free serving and its CAM (DEC-017, QR-04, QR-05, QR-07)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import yaml
from PIL import Image

from leafscan.explain import grad_cam_lowres, target_layer
from leafscan.export import export_onnx, export_with_features, pooled_feature_tensor, seeded_images
from leafscan.inference import preprocess
from leafscan.integrity import ChecksumError, sha256_bytes
from leafscan.model import create_model, model_from_checkpoint
from leafscan.serving import (
    FEATURES,
    INPUT,
    OUTPUT,
    LeafScan,
    class_activation_map,
    heatmap_overlay,
    onnx_session,
)

ROOT = Path(__file__).resolve().parents[1]
APP = yaml.safe_load((ROOT / "configs/app.yaml").read_text())
FILES = {k: ROOT / v for k, v in APP["build"]["files"].items()}
REAL = [*FILES.values(), ROOT / "models/C3-224-FULL.pt", ROOT / "data/raw"]
needs_real_model = pytest.mark.skipif(
    not all(p.exists() for p in REAL), reason="model files and data are not in Git"
)


def assert_cam_parity(model: torch.nn.Module, predict: Path, explain: Path, w, batch) -> None:
    a, b = onnx_session(predict), onnx_session(explain)
    layer = target_layer(model, "bn2")
    for x in batch[:, None]:
        ref = a.run([OUTPUT], {INPUT: x})[0]
        logits, features = b.run([OUTPUT, FEATURES], {INPUT: x})
        assert np.abs(logits - ref).max() < 1e-4
        c = int(ref.argmax())
        cam = class_activation_map(features[0], w[c])
        expected = grad_cam_lowres(model, layer, torch.from_numpy(x), c)
        assert cam.shape == expected.shape and expected.max() > 0.99
        assert np.abs(cam - expected).max() < 1e-3


def test_only_pooling_and_one_linear_layer_follow_bn2() -> None:
    model = create_model("efficientnet_b0", 38, pretrained=False).eval()
    a = torch.randn(1, 1280, 7, 7)
    with torch.no_grad():
        by_hand = a.mean((2, 3)) @ model.classifier.weight.T + model.classifier.bias
        assert torch.allclose(model.forward_head(a), by_hand, atol=1e-6)


def test_cam_matches_grad_cam_synthetic(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = create_model("efficientnet_b0", 5, pretrained=False).eval()
    src, dst = tmp_path / "m.onnx", tmp_path / "m-explain.onnx"
    export_onnx(model, src, 64, opset=18)
    before = sha256_bytes(src)
    weights = export_with_features(src, dst)
    assert sha256_bytes(src) == before  # the approved file is never rewritten
    np.testing.assert_array_equal(weights, model.classifier.weight.detach().numpy())
    rng = np.random.default_rng(0)
    batch = rng.normal(size=(4, 3, 64, 64)).astype(np.float32)
    assert_cam_parity(model, src, dst, weights, batch)


@needs_real_model
def test_cam_matches_grad_cam_on_20_validation_images() -> None:
    model, meta = model_from_checkpoint(ROOT / "models/C3-224-FULL.pt")
    weights = np.load(FILES["cam_weights"], allow_pickle=False)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(ROOT)
        _, batch = seeded_images(Path("data/processed/val.csv"), 20, 7, meta["image_size"])
    assert_cam_parity(model, FILES["predict"], FILES["explain"], weights, batch)


def test_unexpected_head_is_refused(tmp_path: Path) -> None:
    class TwoLayers(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = torch.nn.Conv2d(3, 8, 3)
            self.a, self.b = torch.nn.Linear(8, 8), torch.nn.Linear(8, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b(torch.relu(self.a(self.body(x).mean((2, 3)))))

    path = tmp_path / "two.onnx"
    export_onnx(TwoLayers(), path, 16, opset=18)
    with pytest.raises(ValueError, match="unexpected layers"):
        pooled_feature_tensor(onnx.load(str(path)).graph)


def test_cam_by_hand() -> None:
    features = np.zeros((2, 2, 2), dtype=np.float32)
    features[0, 0, 1], features[1, 1, 0] = 4.0, 4.0
    cam = class_activation_map(features, np.array([1.0, -1.0], dtype=np.float32))
    np.testing.assert_allclose(cam, [[0, 1], [0, 0]], atol=1e-6)  # negative evidence is cut (ReLU)
    assert class_activation_map(features, np.array([-1.0, -1.0])).max() == 0.0
    red = np.asarray(heatmap_overlay(Image.new("RGB", (40, 20)), cam, 0.0))
    assert red.shape == (20, 40, 3) and red[0, -1, 0] > red[0, -1, 2]  # hot corner is red


def test_committed_manifest_matches_the_reports() -> None:
    m = json.loads((ROOT / APP["manifest"]).read_text())
    reports = ROOT / "reports"
    metrics = json.loads((reports / "metrics.json").read_text())["C3"]
    field = json.loads((reports / "field_check.json").read_text())["summary"]
    export = json.loads((reports / "export.json").read_text())
    parity = json.loads((reports / "cam_parity.json").read_text())
    assert m["files"]["predict"]["sha256"] == export["files"]["fp32"]["sha256"]  # DEC-016
    assert m["temperature"] == metrics["temperature_scaling"]["temperature"]
    assert m["field_check"]["top1_hit_rate"] == field["top1_hit_rate"]
    assert len(m["classes"]) == 38 and m["image_size"] == metrics["image_size"]
    assert parity["passed"] and parity["n_images"] >= 20


def test_qr04_01_and_calibrated_top3(tiny_serving: Path) -> None:
    scan = LeafScan(tiny_serving / "serving.json", root=tiny_serving)
    img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (90, 70, 3), dtype=np.uint8))
    x = scan.prepare(img)
    assert np.array_equal(x[0], preprocess(img, scan.image_size))
    top, ms = scan.predict(x, 3)
    assert [p.prob for p in top] == sorted((p.prob for p in top), reverse=True) and ms > 0
    assert len(top) == 3 and scan.temperature == 2.0
    cam = scan.cam(x, top[0].label)
    assert cam.ndim == 2 and cam.min() >= 0.0 and cam.max() <= 1.0


@pytest.mark.parametrize("name", ["predict", "explain", "cam_weights"])
def test_qr07_tampered_serving_file_refused(tiny_serving: Path, name: str) -> None:
    entry = json.loads((tiny_serving / "serving.json").read_text())["files"][name]
    path = tiny_serving / entry["path"]
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ChecksumError, match="does not match"):
        LeafScan(tiny_serving / "serving.json", root=tiny_serving)


def test_serving_does_not_import_torch() -> None:
    code = "import sys, leafscan.serving; print([m for m in ('torch','timm') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
