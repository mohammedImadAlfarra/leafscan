"""End-to-end training smoke test on tiny synthetic data (no downloads, CPU, ~seconds)."""

from pathlib import Path

import pytest
import yaml

from leafscan.config import load_config
from leafscan.evaluate import classification_metrics, majority_class
from leafscan.model import load_checkpoint
from leafscan.train import lr_lambda, train


def test_metrics_count_never_predicted_class_as_zero() -> None:
    m = classification_metrics([0, 0, 1, 2], [0, 0, 1, 1], ["a", "b", "c"])
    assert m["accuracy"] == 0.75
    assert m["per_class"]["c"]["f1"] == 0.0
    assert m["macro_f1"] == pytest.approx((1.0 + 2 / 3 + 0.0) / 3)


def test_majority_class() -> None:
    assert majority_class([2, 1, 2, 0, 2]) == 2


def test_lr_schedule_warmup_then_cosine() -> None:
    f = lr_lambda(warmup_steps=2, total_steps=10)
    assert [round(f(s), 3) for s in (0, 1)] == [0.5, 1.0]
    assert f(2) == pytest.approx(1.0)
    assert f(10) == pytest.approx(0.0, abs=1e-9)


def test_train_c1_end_to_end(tiny_project: Path) -> None:
    summary = train(load_config(tiny_project / "train.yaml"), "C1", run_name="smoke")
    assert summary["epochs_run"] == 2 and summary["n_train"] == 12 and summary["n_val"] == 6
    assert 0.0 <= summary["val_macro_f1"] <= 1.0
    ckpt = load_checkpoint(Path(summary["checkpoint"]))  # checksum verified
    assert ckpt["meta"]["image_size"] == 32 and len(ckpt["meta"]["classes"]) == 3


def test_train_c0_majority(tiny_project: Path) -> None:
    summary = train(load_config(tiny_project / "train.yaml"), "C0", run_name="c0")
    assert summary["val_accuracy"] == pytest.approx(1 / 3)


def test_undecided_unfreezing_is_refused(tiny_project: Path) -> None:
    cfg = load_config(tiny_project / "train.yaml")
    cfg.raw["train"]["conditions"]["C3"]["trainable_blocks"] = None
    with pytest.raises(ValueError, match="D-03"):
        train(cfg, "C3", run_name="c3")


def test_c3_config_matches_d03() -> None:
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/train.yaml").read_text())
    c3 = cfg["train"]["conditions"]["C3"]
    assert c3["backbone"] == "efficientnet_b0"
    assert (c3["trainable_blocks"], c3["head_warmup_epochs"]) == (-1, 2)
    assert (c3["backbone_lr_mult"], c3["epochs"]) == (0.1, 12)


def test_condition_epochs_override_and_full_unfreeze(tiny_project: Path) -> None:
    cfg = load_config(tiny_project / "train.yaml")
    cfg.raw["train"]["conditions"]["C3"] = {
        "backbone": "mobilenetv3_small_050",
        "pretrained": False,
        "trainable_blocks": -1,
        "head_warmup_epochs": 1,
        "epochs": 3,  # default train.epochs in the fixture is 2
    }
    summary = train(cfg, "C3", run_name="c3full")
    trainable = [h["params_trainable"] for h in summary["history"]]
    assert summary["epochs_run"] == 3
    assert trainable[0] < trainable[1] == trainable[2]  # head only, then the whole network


def test_resume_continues_same_run(tiny_project: Path) -> None:
    cfg = load_config(tiny_project / "train.yaml")
    work = tiny_project / "work"
    first = train(cfg, "C1", run_name="r", work_dir=work, stop_after=1)
    assert first["epochs_run"] == 1 and (work / "r-last.pt").exists()
    second = train(cfg, "C1", run_name="r", work_dir=work, resume=True)
    assert second["epochs_run"] == 2
    assert [h["epoch"] for h in second["history"]] == [1, 2]


def test_resume_refuses_tampered_state(tiny_project: Path) -> None:
    from leafscan.model import ChecksumError

    cfg = load_config(tiny_project / "train.yaml")
    work = tiny_project / "work"
    train(cfg, "C1", run_name="t", work_dir=work, stop_after=1)
    last = work / "t-last.pt"
    last.write_bytes(last.read_bytes() + b"x")
    with pytest.raises(ChecksumError):
        train(cfg, "C1", run_name="t", work_dir=work, resume=True)


def test_c3_partial_unfreeze_with_head_warmup(tiny_project: Path) -> None:
    cfg = load_config(tiny_project / "train.yaml")
    cfg.raw["train"]["conditions"]["C3"] = {
        "backbone": "mobilenetv3_small_050",
        "pretrained": False,
        "trainable_blocks": 2,
        "head_warmup_epochs": 1,
        "backbone_lr_mult": 0.1,
    }
    summary = train(cfg, "C3", run_name="c3p")
    trainable = [h["params_trainable"] for h in summary["history"]]
    assert trainable[0] < trainable[1]  # head only in epoch 1, then last 2 stages too
