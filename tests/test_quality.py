"""Tests for Phase 2 quality checks. Tiny synthetic images only."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance

from leafscan.quality import (
    duplicate_groups,
    exclusion_reasons,
    inspect_image,
    near_duplicate_pairs,
    phash_to_words,
    scan_images,
)

EXTS = frozenset({".jpg", ".png"})


def blob_image(seed: int, size: int = 64) -> Image.Image:
    """A smooth random pattern (low-frequency content, like a leaf on a background)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(4, 4, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((size, size), Image.Resampling.BICUBIC)


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    (raw / "Apple___healthy").mkdir(parents=True)
    (raw / "Tomato___Late_blight").mkdir(parents=True)
    base = blob_image(1)
    base.save(raw / "Apple___healthy" / "a.jpg", quality=95)
    (raw / "Apple___healthy" / "a_copy.jpg").write_bytes(
        (raw / "Apple___healthy" / "a.jpg").read_bytes()
    )
    ImageEnhance.Brightness(base).enhance(1.05).save(
        raw / "Apple___healthy" / "a_near.jpg", quality=80
    )
    blob_image(2).save(raw / "Apple___healthy" / "b.jpg")
    base.save(
        raw / "Tomato___Late_blight" / "same_look.jpg", quality=90
    )  # same pixels, other label
    (raw / "Tomato___Late_blight" / "broken.jpg").write_bytes(b"\xff\xd8\xff not really a jpeg")
    return raw


def test_corrupt_file_is_reported_not_raised(raw_dir: Path) -> None:
    rec = inspect_image(raw_dir / "Tomato___Late_blight" / "broken.jpg", "Tomato___Late_blight", 8)
    assert rec.error and rec.phash == ""


def test_scan_is_sorted_and_complete(raw_dir: Path) -> None:
    records = scan_images(raw_dir, EXTS, hash_size=8, workers=1)
    assert [Path(r.path).name for r in records] == [
        "a.jpg",
        "a_copy.jpg",
        "a_near.jpg",
        "b.jpg",
        "broken.jpg",
        "same_look.jpg",
    ]


def test_near_pairs_link_same_label_only(raw_dir: Path) -> None:
    records = [r for r in scan_images(raw_dir, EXTS, hash_size=8, workers=1) if not r.error]
    words = phash_to_words([r.phash for r in records])
    labels = [r.label for r in records]
    names = [Path(r.path).name for r in records]
    linked = {(names[i], names[j]) for i, j, _ in near_duplicate_pairs(words, labels, 12)}
    assert ("a.jpg", "a_near.jpg") in linked
    assert ("a.jpg", "a_copy.jpg") in linked
    assert not any("b.jpg" in pair for pair in linked)
    assert not any("same_look.jpg" in pair for pair in linked)  # other label, never linked
    cross = near_duplicate_pairs(words, labels, 12, same_label_only=False)
    assert any("same_look.jpg" in (names[i], names[j]) for i, j, _ in cross)


def test_phash_words_reject_mixed_lengths() -> None:
    with pytest.raises(ValueError):
        phash_to_words(["0" * 16, "0" * 32])


def test_groups_join_exact_and_near_transitively() -> None:
    sha = ["x", "x", "y", "z", "w"]
    groups = duplicate_groups(5, sha, [(1, 2, 4), (3, 4, 2)])
    assert groups == [0, 0, 0, 3, 3]


def test_exclusion_reasons(raw_dir: Path) -> None:
    records = scan_images(raw_dir, EXTS, hash_size=8, workers=1)
    b_path = next(r.path for r in records if r.path.endswith("b.jpg"))
    reasons = dict(
        zip(
            (Path(r.path).name for r in records),
            exclusion_reasons(records, {b_path: "test"}),
            strict=True,
        )
    )
    assert reasons["a.jpg"] == ""
    assert reasons["a_copy.jpg"].startswith("exact duplicate:")
    assert reasons["a_near.jpg"] == ""  # near duplicates are grouped, not removed
    assert reasons["b.jpg"] == "manual: test"
    assert reasons["broken.jpg"].startswith("corrupt:")


def test_identical_bytes_under_two_labels_is_a_label_conflict(tmp_path: Path) -> None:
    for label in ("Apple___healthy", "Tomato___healthy"):
        (tmp_path / label).mkdir()
        blob_image(3).save(tmp_path / label / "x.png")
    records = scan_images(tmp_path, EXTS, hash_size=8, workers=1)
    assert all(r.startswith("label conflict") for r in exclusion_reasons(records, {}))
