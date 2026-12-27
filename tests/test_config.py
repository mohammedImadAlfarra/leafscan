"""Smoke tests for config loading and seeding."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from leafscan.config import load_config, seed_everything

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_project_config() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "train.yaml")
    assert isinstance(cfg.seed, int)
    assert cfg.paths.raw_dir == Path("data/raw")


def test_load_config_rejects_non_mapping(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n")
    with pytest.raises(ValueError):
        load_config(bad)


def test_seed_everything_is_repeatable() -> None:
    seed_everything(7)
    first = (random.random(), np.random.rand(), torch.rand(1).item())
    seed_everything(7)
    second = (random.random(), np.random.rand(), torch.rand(1).item())
    assert first == second
