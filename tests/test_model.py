"""Phase 5 model tests: freezing, BatchNorm handling, safe checkpoints (QR-07). No downloads."""

from pathlib import Path

import pytest
import torch
from torch import nn

from leafscan.model import (
    ChecksumError,
    checksum_path,
    count_parameters,
    create_model,
    freeze_backbone,
    load_checkpoint,
    model_from_checkpoint,
    save_checkpoint,
    set_train_mode,
)

TINY = "mobilenetv3_small_050"


@pytest.fixture
def tiny_model() -> nn.Module:
    torch.manual_seed(0)
    return create_model(TINY, num_classes=3, pretrained=False)


@pytest.fixture
def tmp_checkpoint(tiny_model: nn.Module, tmp_path: Path) -> Path:
    path = tmp_path / "models" / "tiny.pt"
    save_checkpoint(path, tiny_model, {"backbone": TINY, "classes": ["a", "b", "c"], "epoch": 1})
    return path


def test_new_head_has_num_classes(tiny_model: nn.Module) -> None:
    assert tiny_model(torch.zeros(2, 3, 64, 64)).shape == (2, 3)


def test_freeze_backbone_leaves_only_head_trainable(tiny_model: nn.Module) -> None:
    freeze_backbone(tiny_model)
    trainable, total = count_parameters(tiny_model)
    head = tiny_model.get_classifier()
    assert trainable == sum(p.numel() for p in head.parameters())
    assert 0 < trainable < total


def test_frozen_batchnorm_stays_in_eval_mode(tiny_model: nn.Module) -> None:
    freeze_backbone(tiny_model)
    set_train_mode(tiny_model)
    bns = [m for m in tiny_model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert bns and all(not m.training for m in bns)
    assert tiny_model.get_classifier().training


def test_checkpoint_roundtrip(tiny_model: nn.Module, tmp_checkpoint: Path) -> None:
    model, meta = model_from_checkpoint(tmp_checkpoint)
    assert meta["classes"] == ["a", "b", "c"]
    x = torch.randn(1, 3, 64, 64)
    tiny_model.eval()
    assert torch.equal(model(x), tiny_model(x))


def test_qr07_01_tampered_checkpoint_refused(tmp_checkpoint: Path) -> None:
    tmp_checkpoint.write_bytes(tmp_checkpoint.read_bytes() + b"x")
    with pytest.raises(ChecksumError, match="mismatch"):
        load_checkpoint(tmp_checkpoint)


def test_qr07_02_missing_checksum_refused(tmp_checkpoint: Path) -> None:
    checksum_path(tmp_checkpoint).unlink()
    with pytest.raises(ChecksumError, match="no checksum"):
        load_checkpoint(tmp_checkpoint)


def test_qr07_03_pickled_code_is_not_executed(tmp_path: Path) -> None:
    """A checkpoint whose checksum matches but contains arbitrary objects is still refused."""

    class Evil:
        def __reduce__(self) -> tuple[object, tuple[str]]:
            return (print, ("pwned",))

    path = tmp_path / "evil.pt"
    torch.save({"state_dict": {}, "meta": Evil()}, path)
    from leafscan.model import sha256_bytes

    checksum_path(path).write_text(sha256_bytes(path))
    with pytest.raises(Exception, match=r"(?i)weights.only|unsupported|global"):
        load_checkpoint(path)


def test_set_trainable_blocks_unfreezes_from_the_top(tiny_model: nn.Module) -> None:
    from leafscan.model import backbone_stages, set_trainable_blocks

    head_only = (set_trainable_blocks(tiny_model, 0), count_parameters(tiny_model)[0])[1]
    set_trainable_blocks(tiny_model, 1)
    last_stage = backbone_stages(tiny_model)[-1]
    assert all(p.requires_grad for p in last_stage.parameters())
    assert not any(p.requires_grad for p in backbone_stages(tiny_model)[0].parameters())
    assert count_parameters(tiny_model)[0] > head_only
    set_trainable_blocks(tiny_model, -1)
    assert count_parameters(tiny_model)[0] == count_parameters(tiny_model)[1]
