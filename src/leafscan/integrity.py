"""File integrity helpers shared by training, export and serving (QR-07); no torch import here."""

from __future__ import annotations

import hashlib
from pathlib import Path


class ChecksumError(RuntimeError):
    """The file bytes do not match the recorded SHA-256: refuse to load (QR-07)."""


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checksum_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def write_checksum(path: Path) -> str:
    digest = sha256_bytes(path)
    checksum_path(path).write_text(f"{digest}  {path.name}\n")
    return digest
