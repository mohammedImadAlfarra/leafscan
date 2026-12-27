"""Phase 3 split tests: QR-01 (reproducible), QR-02 (no leakage), QR-03 (frozen test set).

Synthetic rows for the algorithm; the committed manifests in data/processed/ for the real split.
"""

import random
from collections import Counter
from pathlib import Path

import pytest

from leafscan.data import (
    SPLITS,
    make_split_frames,
    read_manifest,
    sha256_file,
    stratified_group_subset,
    write_manifest,
)

REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"
FROZEN = REPO / "tests" / "data" / "frozen_test_manifest.sha256"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


@pytest.fixture
def synthetic_rows() -> list[dict[str, str]]:
    """3 classes x 200 images; ~10% of images in duplicate groups of size 2-5."""
    rng = random.Random(0)
    rows = []
    for c in range(3):
        i = 0
        g = 0
        while i < 200:
            size = rng.choice([1] * 18 + [2, 3, 5])
            for _ in range(min(size, 200 - i)):
                rows.append(
                    {
                        "path": f"data/raw/C{c}/img_{i:03d}.jpg",
                        "label": f"C{c}",
                        "group_id": f"c{c}g{g:03d}",
                        "sha256": f"{c:02d}{i:062d}",
                    }
                )
                i += 1
            g += 1
    return rows


def assert_no_leak(frames: dict[str, list[dict[str, str]]]) -> None:
    for col in ("group_id", "sha256", "path"):
        seen: set[str] = set()
        for name in SPLITS:
            values = {r[col] for r in frames[name]}
            assert seen.isdisjoint(values), f"{col} appears in two splits"
            seen |= values


def test_qr02_01_no_group_or_hash_crosses_splits(synthetic_rows: list[dict[str, str]]) -> None:
    assert_no_leak(make_split_frames(synthetic_rows, RATIOS, seed=0))


def test_qr01_01_same_seed_same_split_hash(
    synthetic_rows: list[dict[str, str]], tmp_path: Path
) -> None:
    def hashes(seed: int, rows: list[dict[str, str]]) -> list[str]:
        frames = make_split_frames(rows, RATIOS, seed)
        return [write_manifest(tmp_path / f"{seed}_{n}.csv", frames[n]) for n in SPLITS]

    shuffled = synthetic_rows[:]
    random.Random(1).shuffle(shuffled)  # input order must not matter
    assert hashes(0, synthetic_rows) == hashes(0, shuffled)
    assert hashes(0, synthetic_rows) != hashes(1, synthetic_rows)


def test_split_is_stratified_and_complete(synthetic_rows: list[dict[str, str]]) -> None:
    frames = make_split_frames(synthetic_rows, RATIOS, seed=0)
    assert sum(len(f) for f in frames.values()) == len(synthetic_rows)
    for name, share in RATIOS.items():
        per_class = Counter(r["label"] for r in frames[name])
        for label in ("C0", "C1", "C2"):
            assert abs(per_class[label] / 200 - share) < 0.02


def test_duplicate_groups_reach_every_split(synthetic_rows: list[dict[str, str]]) -> None:
    frames = make_split_frames(synthetic_rows, RATIOS, seed=0)
    sizes = Counter(r["group_id"] for r in synthetic_rows)
    for name in SPLITS:
        assert any(sizes[r["group_id"]] > 1 for r in frames[name]), (
            f"{name} has no multi-image group"
        )


def test_split_rejects_bad_ratios(synthetic_rows: list[dict[str, str]]) -> None:
    with pytest.raises(ValueError):
        make_split_frames(synthetic_rows, {"train": 0.8, "val": 0.1}, seed=0)


def test_group_spanning_two_labels_is_rejected(synthetic_rows: list[dict[str, str]]) -> None:
    bad = [*synthetic_rows, {**synthetic_rows[0], "path": "x.jpg", "label": "C9"}]
    with pytest.raises(ValueError, match="spans labels"):
        make_split_frames(bad, RATIOS, seed=0)


def test_subset_keeps_classes_groups_and_fraction(synthetic_rows: list[dict[str, str]]) -> None:
    subset = stratified_group_subset(synthetic_rows, 0.1, seed=0)
    per_class = Counter(r["label"] for r in subset)
    assert set(per_class) == {"C0", "C1", "C2"}
    assert all(15 <= n <= 25 for n in per_class.values())
    full_groups = Counter(r["group_id"] for r in synthetic_rows)
    sub_groups = Counter(r["group_id"] for r in subset)
    assert all(sub_groups[g] == full_groups[g] for g in sub_groups)  # whole groups only
    assert subset == stratified_group_subset(synthetic_rows, 0.1, seed=0)


# ---- the real, committed split ---------------------------------------------------------------

needs_manifests = pytest.mark.skipif(
    not (PROCESSED / "test.csv").exists(), reason="manifests not generated (make splits)"
)


@needs_manifests
def test_qr03_01_test_manifest_hash_frozen() -> None:
    frozen = FROZEN.read_text().split()[0]
    assert sha256_file(PROCESSED / "test.csv") == frozen


@needs_manifests
def test_qr02_02_committed_manifests_do_not_leak() -> None:
    assert_no_leak({name: read_manifest(PROCESSED / f"{name}.csv") for name in SPLITS})
