"""Tests for field-photo selection and integrity (Phase 7, D-04). Synthetic inputs, no network."""

from pathlib import Path

import pytest
import yaml

from leafscan.data import git_blob_sha1, select_field_samples

CLASSES = ["A___x", "B___y", "C___z"]
MAP = {"a leaf": "A___x", "b leaf": "B___y", "c leaf": "C___z"}
FILES = {
    "a leaf": [f"test/a leaf/{i}.jpg" for i in range(5)],
    "b leaf": [f"test/b leaf/{i}.jpg" for i in range(5)],
    "c leaf": ["test/c leaf/only.jpg"],
    "unmapped": ["test/unmapped/0.jpg"],
}


def test_every_class_once_before_any_class_twice() -> None:
    picked = select_field_samples(FILES, MAP, CLASSES, n_total=3, max_per_class=2, seed=42)
    assert sorted(label for _, _, label in picked) == sorted(CLASSES)


def test_cap_per_class_total_and_small_classes() -> None:
    picked = select_field_samples(FILES, MAP, CLASSES, n_total=10, max_per_class=2, seed=42)
    labels = [label for _, _, label in picked]
    assert len(picked) == 5  # 2 + 2 + 1: "c leaf" has a single file
    assert labels.count("C___z") == 1 and max(labels.count(c) for c in CLASSES) == 2
    assert len({path for path, _, _ in picked}) == len(picked)
    assert all("unmapped" not in path for path, _, _ in picked)
    assert len(select_field_samples(FILES, MAP, CLASSES, 4, 2, seed=42)) == 4


def test_selection_is_seeded() -> None:
    a = select_field_samples(FILES, MAP, CLASSES, 5, 2, seed=42)
    assert a == select_field_samples(FILES, MAP, CLASSES, 5, 2, seed=42)
    others = [select_field_samples(FILES, MAP, CLASSES, 5, 2, seed=s) for s in range(1, 6)]
    assert any(o != a for o in others)


def test_excluded_file_replaced_by_next_seeded_pick_of_its_class() -> None:
    before = select_field_samples(FILES, MAP, CLASSES, 5, 2, seed=42)
    dropped = next(p for p, src, _ in before if src == "a leaf")
    after = select_field_samples(FILES, MAP, CLASSES, 5, 2, seed=42, exclude={dropped})
    assert dropped not in [p for p, _, _ in after] and len(after) == 5
    assert [r for r in before if r[1] != "a leaf"] == [r for r in after if r[1] != "a leaf"]


def test_mapping_to_unknown_class_refused() -> None:
    with pytest.raises(ValueError, match="unknown"):
        select_field_samples(FILES, {"a leaf": "Not___ours"}, CLASSES, 3, 1, seed=42)


def test_git_blob_sha1_matches_git() -> None:
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_field_label_map_targets_our_classes() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "configs/field.yaml").read_text())
    classes = (root / "data/processed/classes.json").read_text()
    assert all(f'"{label}"' in classes for label in cfg["label_map"].values())
    assert "Bell_pepper leaf spot" not in cfg["label_map"]  # ambiguous, excluded


def test_no_field_photo_in_published_files() -> None:
    """DEC-013: field photos are never shown; only aggregate numbers are published."""
    root = Path(__file__).resolve().parents[1]
    figures = root / "reports/figures"
    assert not [p.name for p in figures.rglob("*") if "field" in p.name.lower()]
    texts = [
        root / "README.md",
        *(root / "docs/report").glob("*.md"),
        *(root / "reports").rglob("*.md"),
    ]
    for path in (p for p in texts if p.exists()):
        assert "field_samples/field_" not in path.read_text(), path
