"""Tests for safe archive extraction (Phase 1). Synthetic zips only, no real data."""

import zipfile
from pathlib import Path

import pytest

from leafscan.data import UnsafeArchiveError, count_images, extract_class_images, sha256_file

EXTS = frozenset({".jpg", ".jpeg", ".png"})


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def test_extract_merges_train_and_val_into_class_folders(tmp_path: Path) -> None:
    zp = make_zip(
        tmp_path / "pv.zip",
        {
            "PlantVillage/train/Tomato___Late_blight/a.JPG": b"a",
            "PlantVillage/val/Tomato___Late_blight/b.JPG": b"b",
            "PlantVillage/train/Corn_(maize)___healthy/c.jpg": b"c",
            "PlantVillage/README.txt": b"ignored",
        },
    )
    out = tmp_path / "raw"
    counts = extract_class_images(zp, out, EXTS)
    assert counts == {"Tomato___Late_blight": 2, "Corn_(maize)___healthy": 1}
    assert count_images(out, EXTS) == {"Corn_(maize)___healthy": 1, "Tomato___Late_blight": 2}
    assert (out / "Tomato___Late_blight" / "b.JPG").read_bytes() == b"b"


def test_extract_is_idempotent(tmp_path: Path) -> None:
    zp = make_zip(tmp_path / "pv.zip", {"train/Apple___healthy/a.jpg": b"a"})
    out = tmp_path / "raw"
    extract_class_images(zp, out, EXTS)
    assert extract_class_images(zp, out, EXTS) == {"Apple___healthy": 1}


@pytest.mark.parametrize(
    "member",
    ["../evil/x.jpg", "/abs/Apple___healthy/x.jpg", "loose.jpg", "train/bad;name/x.jpg"],
)
def test_extract_rejects_unsafe_members(tmp_path: Path, member: str) -> None:
    zp = make_zip(tmp_path / "pv.zip", {member: b"x"})
    with pytest.raises(UnsafeArchiveError):
        extract_class_images(zp, tmp_path / "raw", EXTS)


def test_extract_refuses_collision_with_different_content(tmp_path: Path) -> None:
    zp = make_zip(
        tmp_path / "pv.zip",
        {"train/Apple___healthy/a.jpg": b"one", "val/Apple___healthy/a.jpg": b"two"},
    )
    with pytest.raises(UnsafeArchiveError, match="collision"):
        extract_class_images(zp, tmp_path / "raw", EXTS)


def test_sha256_file(tmp_path: Path) -> None:
    f = tmp_path / "f.bin"
    f.write_bytes(b"abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
