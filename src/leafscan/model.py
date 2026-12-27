"""Backbones, freezing and safe checkpoints (QR-07).

All models come from one timm factory. Checkpoints are a ``state_dict`` plus plain metadata,
written with a ``.sha256`` file; loading verifies the checksum first, then uses
``torch.load(..., weights_only=True)`` so no pickled code can run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn

from leafscan.integrity import ChecksumError as ChecksumError
from leafscan.integrity import checksum_path as checksum_path
from leafscan.integrity import sha256_bytes as sha256_bytes


def create_model(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """timm backbone with a new classification head of ``num_classes`` outputs."""
    model: nn.Module = timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)
    return model


def classifier_parameters(model: nn.Module) -> list[nn.Parameter]:
    head = model.get_classifier()  # type: ignore[operator]
    if not isinstance(head, nn.Module):
        raise TypeError("model has no classifier module")
    return list(head.parameters())


def freeze_backbone(model: nn.Module) -> None:
    """Only the classifier head stays trainable (conditions C1 and C2)."""
    head_ids = {id(p) for p in classifier_parameters(model)}
    for p in model.parameters():
        p.requires_grad = id(p) in head_ids


def backbone_stages(model: nn.Module) -> list[nn.Module]:
    """Backbone stages from input to output: timm's ``blocks`` (EfficientNet / MobileNetV3), with
    the final 1x1 ``conv_head`` (+ ``bn2``) counted as part of the last stage."""
    blocks = getattr(model, "blocks", None)
    if not isinstance(blocks, nn.Sequential):
        raise TypeError(f"{type(model).__name__} has no timm 'blocks' sequence")
    stages: list[nn.Module] = list(blocks)
    tail = [
        m for name in ("conv_head", "bn2") if isinstance(m := getattr(model, name, None), nn.Module)
    ]
    if tail:
        stages[-1] = nn.ModuleList([stages[-1], *tail])
    return stages


def set_trainable_blocks(model: nn.Module, n_blocks: int) -> None:
    """Head always trainable; plus the last ``n_blocks`` backbone stages (-1 = whole network).

    ``n_blocks = 0`` is the frozen-backbone setting of C1/C2; C3 uses the value decided in D-03.
    """
    if n_blocks < 0:
        for p in model.parameters():
            p.requires_grad = True
        return
    freeze_backbone(model)
    stages = backbone_stages(model)
    for stage in stages[len(stages) - n_blocks :] if n_blocks else []:
        for p in stage.parameters():
            p.requires_grad = True


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def set_train_mode(model: nn.Module) -> None:
    """``model.train()``, but BatchNorm layers with frozen weights stay in eval mode.

    Otherwise their running mean/variance would still drift towards the new data while their
    weights cannot adapt, which silently changes a "frozen" backbone.
    """
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            params = list(module.parameters(recurse=False))
            if params and not any(p.requires_grad for p in params):
                module.eval()


def save_state(path: Path, state: dict[str, Any]) -> str:
    """``torch.save`` + ``.sha256`` file (written via a temp file, so a crash never leaves a
    half-written checkpoint). ``state`` may hold only tensors and plain types, so that
    ``weights_only=True`` can load it. Returns the checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    digest = sha256_bytes(tmp)
    tmp.replace(path)
    checksum_path(path).write_text(f"{digest}  {path.name}\n")
    return digest


def save_checkpoint(path: Path, model: nn.Module, meta: dict[str, Any]) -> str:
    """Model checkpoint ``{"state_dict", "meta"}`` with its ``.sha256``; returns the checksum."""
    return save_state(path, {"state_dict": model.state_dict(), "meta": meta})


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Verify the SHA-256, then load with ``weights_only=True`` (QR-07)."""
    expected_file = checksum_path(path)
    if not expected_file.exists():
        raise ChecksumError(f"no checksum file for {path.name}")
    expected = expected_file.read_text().split()[0]
    if sha256_bytes(path) != expected:
        raise ChecksumError(f"checksum mismatch for {path.name}")
    checkpoint: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint


def model_from_checkpoint(path: Path) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the architecture from metadata and load the verified weights (eval mode)."""
    checkpoint = load_checkpoint(path)
    meta = checkpoint["meta"]
    model = create_model(meta["backbone"], len(meta["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, meta
