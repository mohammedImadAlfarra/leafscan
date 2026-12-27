"""Phase 9 ONNX export, parity and INT8 (QR-05)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from leafscan.export import (
    PARITY_TOL,
    export_onnx,
    onnx_logits,
    onnx_session,
    parity,
    quantize_dynamic_int8,
    quantize_static_int8,
)
from leafscan.inference import preprocess
from leafscan.model import ChecksumError, create_model

SIZE = 64


def images(n: int, seed: int) -> np.ndarray:
    """``n`` random RGB images through the shared ``preprocess`` (QR-04): (n, 3, SIZE, SIZE)."""
    rng = np.random.default_rng(seed)
    pics = [Image.fromarray(rng.integers(0, 256, (90, 70, 3), dtype=np.uint8)) for _ in range(n)]
    return np.stack([preprocess(p, SIZE) for p in pics])


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[torch.nn.Module, Path]:
    torch.manual_seed(0)
    model = create_model("efficientnet_b0", 38, pretrained=False).eval()
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    export_onnx(model, path, SIZE, opset=18)
    return model, path


def test_qr05_01_fp32_onnx_matches_pytorch(exported: tuple[torch.nn.Module, Path]) -> None:
    model, path = exported
    report = parity(model, onnx_session(path), images(10, seed=1))
    assert report["n_images"] == 10 and report["passed"]
    assert report["max_abs_diff"] < PARITY_TOL
    assert report["same_top1"] == 10


def test_exported_file_has_no_local_paths(exported: tuple[torch.nn.Module, Path]) -> None:
    """DEC-020: the exporter's stack traces would publish folders of this machine."""
    data = exported[1].read_bytes()
    assert b"site-packages" not in data and b"stack_trace" not in data
    assert str(Path.home()).encode() not in data


def test_dynamic_batch_axis(exported: tuple[torch.nn.Module, Path]) -> None:
    _, path = exported
    session = onnx_session(path, threads=1)
    assert onnx_logits(session, images(3, seed=2)).shape == (3, 38)


def test_session_refuses_tampered_or_unchecked_file(
    exported: tuple[torch.nn.Module, Path], tmp_path: Path
) -> None:
    _, path = exported
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ChecksumError, match="no checksum"):
        onnx_session(bad)
    (tmp_path / "bad.onnx.sha256").write_text(path.with_suffix(".onnx.sha256").read_text())
    with pytest.raises(ChecksumError, match="does not match"):
        onnx_session(bad)


def test_int8_models_are_smaller_and_run(
    exported: tuple[torch.nn.Module, Path], tmp_path: Path
) -> None:
    _, path = exported
    dyn, sta = tmp_path / "dyn.onnx", tmp_path / "static.onnx"
    quantize_dynamic_int8(path, dyn)
    quantize_static_int8(path, sta, list(images(4, seed=3)))
    for q in (dyn, sta):
        assert q.stat().st_size < path.stat().st_size / 2
        assert not q.with_suffix(".prep.onnx").exists()
        assert onnx_logits(onnx_session(q), images(2, seed=4)).shape == (2, 38)


def candidate(acc: float, f1: float, size: int, p95: dict[str, float]) -> dict[str, object]:
    return {"accuracy": acc, "macro_f1": f1, "bytes": size, "p95_ms": p95}


TARGETS = {"max_drop": 0.01, "min_size_ratio": 3.0, "min_p95_speedup": 1.5}


def test_targets_need_every_check_in_both_thread_settings() -> None:
    from leafscan.export import meets_targets

    base = candidate(0.9977, 0.9966, 16_720_000, {"1_thread": 12.9, "default_threads": 8.4})
    good = candidate(0.9900, 0.9880, 4_600_000, {"1_thread": 8.0, "default_threads": 5.0})
    assert meets_targets(good, base, TARGETS)["all"]
    # fast with 1 thread only -> refused (the default-thread setting matters too)
    one = candidate(0.9970, 0.9960, 5_240_000, {"1_thread": 8.0, "default_threads": 13.2})
    checks = meets_targets(one, base, TARGETS)
    assert checks["p95_speedup_1_thread"] and not checks["p95_speedup_default_threads"]
    assert not checks["all"]
    # 1.1 points less accurate -> refused even if fast and small
    worse = candidate(0.9867, 0.9960, 4_000_000, {"1_thread": 5.0, "default_threads": 3.0})
    assert not meets_targets(worse, base, TARGETS)["accuracy_within_1_point"]


def test_batched_logits_same_images_for_every_predictor(tmp_path: Path) -> None:
    from leafscan.export import batched_logits

    rng = np.random.default_rng(5)
    paths = []
    for k in range(5):
        p = tmp_path / f"{k}.png"
        Image.fromarray(rng.integers(0, 256, (40, 30, 3), dtype=np.uint8)).save(p)
        paths.append(str(p))
    out = batched_logits(
        {"mean": lambda x: x.mean(axis=(2, 3)), "max": lambda x: x.max(axis=(2, 3))},
        paths,
        SIZE,
        batch=2,
    )
    assert out["mean"].shape == (5, 3) and out["max"].shape == (5, 3)
    expected = np.stack([preprocess(Image.open(p), SIZE) for p in paths]).mean(axis=(2, 3))
    np.testing.assert_allclose(out["mean"], expected, rtol=1e-6)


def test_qr05_02_int8_drop_reported_in_points() -> None:
    from leafscan.export import drop_vs_reference

    d = drop_vs_reference(
        {"accuracy": 0.9900, "macro_f1": 0.9850}, {"accuracy": 0.9966, "macro_f1": 0.9944}
    )
    assert d["accuracy_drop_points"] == pytest.approx(0.66)
    assert d["macro_f1_drop_points"] == pytest.approx(0.94)


def test_exported_test_eval_guards(tmp_path: Path) -> None:
    from leafscan.export import check_test_eval_allowed

    out, sel = tmp_path / "metrics_exported.json", tmp_path / "export_val.json"
    with pytest.raises(RuntimeError, match="frozen"):
        check_test_eval_allowed(out, sel, "a", "b")
    with pytest.raises(RuntimeError, match="validation first"):
        check_test_eval_allowed(out, sel, "a", "a")
    sel.write_text("{}")
    check_test_eval_allowed(out, sel, "a", "a")  # allowed exactly now
    out.write_text("{}")
    with pytest.raises(RuntimeError, match="once"):
        check_test_eval_allowed(out, sel, "a", "a")
