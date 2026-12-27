"""Phase 7 evaluation: calibration/confusion functions and the one-time test-evaluation script."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from leafscan.config import load_config
from leafscan.data import sha256_file
from leafscan.evaluate import (
    confusion_counts,
    expected_calibration_error,
    fit_temperature,
    nll,
    reliability_bins,
    softmax,
    top_confused_pairs,
)
from leafscan.train import train

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_test.py"


def test_ece_known_value() -> None:
    # 4 samples, all with confidence 0.9, half correct -> ECE = |0.5 - 0.9| = 0.4
    probs = np.array([[0.9, 0.1]] * 4)
    assert expected_calibration_error(probs, np.array([0, 0, 1, 1]), n_bins=10) == pytest.approx(
        0.4
    )
    assert expected_calibration_error(probs, np.array([0, 0, 0, 0]), n_bins=10) == pytest.approx(
        0.1
    )


def test_reliability_bins_cover_every_sample() -> None:
    rng = np.random.default_rng(0)
    probs = softmax(rng.normal(size=(200, 5)) * 3)
    bins = reliability_bins(probs, rng.integers(0, 5, 200), n_bins=15)
    assert len(bins) == 15 and sum(b["count"] for b in bins) == 200


def test_confusion_and_top_pairs() -> None:
    cm = confusion_counts([0, 0, 1, 1, 2, 2], [0, 1, 1, 0, 1, 1], 3)
    assert cm.tolist() == [[1, 1, 0], [1, 1, 0], [0, 2, 0]]
    pairs = top_confused_pairs(cm, ["a", "b", "c"], k=2)
    assert pairs == [
        {"true": "c", "predicted": "b", "count": 2},
        {"true": "a", "predicted": "b", "count": 1},
    ]


def test_temperature_fixes_overconfidence_without_changing_predictions() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 500)
    logits = rng.normal(size=(500, 4))
    logits[np.arange(500), y] += 1.0
    logits *= 6  # overconfident
    t = fit_temperature(logits, y)
    assert t > 1.0 and nll(logits, y, t) < nll(logits, y)
    assert (softmax(logits, t).argmax(1) == logits.argmax(1)).all()


def run_script(project: Path) -> None:
    eval_cfg = {
        "conditions": ["C0", "C1"],
        "checkpoints": {"C1": "models/c1.pt"},
        "ece_bins": 5,
        "top_confused_pairs": 3,
        "temperature_scaling": ["C1"],
        "batch_size": 4,
        "num_workers": 0,
    }
    (project / "eval.yaml").write_text(yaml.safe_dump(eval_cfg))
    argv = [str(SCRIPT), "--config", "train.yaml", "--eval-config", "eval.yaml"]
    old = sys.argv
    sys.argv = argv
    try:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    finally:
        sys.argv = old


@pytest.fixture
def evaluated(tiny_project: Path) -> Path:
    train(load_config(tiny_project / "train.yaml"), "C1", run_name="c1")
    frozen = tiny_project / "tests/data/frozen_test_manifest.sha256"
    frozen.parent.mkdir(parents=True)
    frozen.write_text(sha256_file(tiny_project / "data/processed/test.csv") + "  test.csv\n")
    return tiny_project


def test_script_writes_metrics_once_per_condition(evaluated: Path) -> None:
    run_script(evaluated)
    m = json.loads((evaluated / "reports/metrics.json").read_text())
    assert set(m) == {"C0", "C1"} and m["C1"]["n_test"] == 6
    assert (
        m["C1"]["checkpoint_sha256"] == (evaluated / "models/c1.pt.sha256").read_text().split()[0]
    )
    ts = m["C1"]["temperature_scaling"]
    assert ts["temperature"] > 0 and ts["fitted_on"].startswith("validation")
    assert (evaluated / "reports/eval/test_predictions_C1.csv").read_text().count("\n") == 7
    with pytest.raises(RuntimeError, match="once per condition"):
        run_script(evaluated)


def test_qr03_02_changed_test_manifest_refused(evaluated: Path) -> None:
    test_csv = evaluated / "data/processed/test.csv"
    test_csv.write_text(test_csv.read_text() + "data/raw/x.png,Apple___healthy,gx,x\n")
    with pytest.raises(RuntimeError, match="frozen"):
        run_script(evaluated)
    assert not (evaluated / "reports/metrics.json").exists()


FIELD_SCRIPT = SCRIPT.parent / "field_check.py"


def run_field(project: Path) -> None:
    old = sys.argv
    sys.argv = [str(FIELD_SCRIPT), "--config", "train.yaml", "--condition", "C1"]
    try:
        runpy.run_path(str(FIELD_SCRIPT), run_name="__main__")
    finally:
        sys.argv = old


def make_field(project: Path) -> Path:
    from PIL import Image

    field = project / "data/field_samples"
    field.mkdir(parents=True)
    rows = ["file,label,plantdoc_class,source_url,license,width,height,sha256,visible_mark"]
    for i, label in enumerate(["Apple___healthy", "Tomato___Late_blight"]):
        name = f"field_{i:02d}.jpg"
        Image.new("RGB", (60, 30), (40 * i, 120, 40)).save(field / name)  # non-square on purpose
        mark = "none seen" if i else "Alamy watermark"
        rows.append(f"{name},{label},x,u,l,60,30,{sha256_file(field / name)},{mark}")
    (field / "manifest.csv").write_text("\n".join(rows) + "\n")
    return field


def test_field_check_runs_once_and_publishes_numbers_only(evaluated: Path) -> None:
    run_script(evaluated)
    make_field(evaluated)
    run_field(evaluated)
    out = json.loads((evaluated / "reports/field_check.json").read_text())
    s = out["summary"]
    assert s["n_photos"] == 2 and 0 <= s["top1_hit_rate"] <= s["top3_hit_rate"] <= 1
    assert s["n_with_visible_mark"] == 1
    md = (evaluated / "reports/field_check.md").read_text()
    assert "![" not in md and "field_samples/field_" not in md  # DEC-013: no photo shown
    with pytest.raises(RuntimeError, match="run once"):
        run_field(evaluated)


def test_field_check_refuses_changed_photo(evaluated: Path) -> None:
    run_script(evaluated)
    field = make_field(evaluated)
    (field / "field_00.jpg").write_bytes((field / "field_00.jpg").read_bytes() + b"x")
    with pytest.raises(ValueError, match="manifest"):
        run_field(evaluated)
