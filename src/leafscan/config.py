"""Run configuration loading and global seeding (QR-01)."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    processed_dir: Path
    field_dir: Path
    models_dir: Path
    reports_dir: Path


@dataclass(frozen=True)
class Config:
    seed: int
    paths: Paths
    raw: dict[str, Any]


def load_config(path: str | Path) -> Config:
    """Read a YAML config file into a typed, immutable Config."""
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must be a mapping")
    paths = Paths(**{key: Path(value) for key, value in data["paths"].items()})
    return Config(seed=int(data["seed"]), paths=paths, raw=data)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch so runs are repeatable (QR-01)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
