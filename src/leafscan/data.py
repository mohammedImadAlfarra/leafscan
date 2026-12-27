"""Data handling for PlantVillage.

Phase 1: safe extraction of the downloaded archive into ``data/raw/<class>/`` and class counting.
Phase 3: leakage-safe stratified group split, SUBSET sampling and manifests.
Phase 4: train/eval transforms, ``LeafDataset`` and seeded ``DataLoader``.
Phase 7: seeded selection and integrity check of field photos (D-04); never used for training.
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
import zipfile
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import albumentations as A  # noqa: N812 (library convention)
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, get_worker_info

from leafscan.inference import normalize, preprocess

# PlantVillage class folders look like "Tomato___Late_blight" or "Corn_(maize)___healthy".
CLASS_NAME_RE = re.compile(r"^[A-Za-z0-9_(),\- ]+$")


class UnsafeArchiveError(ValueError):
    """Raised when an archive member could escape the output folder or has an unexpected name."""


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks so large archives do not fill memory."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _class_and_file(member: str, image_exts: frozenset[str]) -> tuple[str, str] | None:
    """Map an archive member to (class, filename); None for non-image entries.

    The class is the image's parent folder; wrapper folders above it (e.g. ``PlantVillage/train``)
    are ignored, so the train/val parts of a mirror merge into one folder per class.
    """
    path = PurePosixPath(member.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise UnsafeArchiveError(f"unsafe path in archive: {member!r}")
    if path.suffix.lower() not in image_exts:
        return None
    if len(path.parts) < 2:
        raise UnsafeArchiveError(f"image outside a class folder: {member!r}")
    class_name, file_name = path.parts[-2], path.name
    if not CLASS_NAME_RE.fullmatch(class_name):
        raise UnsafeArchiveError(f"unexpected class folder name: {class_name!r}")
    return class_name, file_name


def extract_class_images(zip_path: Path, out_dir: Path, image_exts: frozenset[str]) -> Counter[str]:
    """Extract image files from ``zip_path`` into ``out_dir/<class>/<file>``.

    Archive content is untrusted: member paths are validated, symlinks and non-images are skipped,
    and two different files that would land on the same name raise instead of overwriting.
    Re-running is safe: identical existing files are kept. Returns images per class.
    """
    counts: Counter[str] = Counter()
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
                continue  # folders and symlinks
            mapped = _class_and_file(info.filename, image_exts)
            if mapped is None:
                continue
            class_name, file_name = mapped
            target = out_dir / class_name / file_name
            data = archive.read(info)
            if target.exists():
                if target.read_bytes() != data:
                    raise UnsafeArchiveError(f"name collision with different content: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            counts[class_name] += 1
    return counts


def count_images(raw_dir: Path, image_exts: frozenset[str]) -> dict[str, int]:
    """Number of image files per class folder in ``raw_dir``, sorted by class name."""
    return {
        folder.name: sum(1 for f in folder.iterdir() if f.suffix.lower() in image_exts)
        for folder in sorted(p for p in raw_dir.iterdir() if p.is_dir())
    }


# --------------------------------------------------------------------------------------------
# Phase 3: leakage-safe stratified group split (QR-01, QR-02, QR-03)
# --------------------------------------------------------------------------------------------

SPLITS = ("train", "val", "test")
MANIFEST_FIELDS = ("path", "label", "group_id", "sha256")


def read_index(path: Path) -> list[dict[str, str]]:
    """Rows of ``image_index.csv`` that are kept (empty ``exclude_reason``), as manifest rows."""
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            {field: row[field] for field in MANIFEST_FIELDS}
            for row in csv.DictReader(fh)
            if not row["exclude_reason"]
        ]


def _groups_by_label(rows: list[dict[str, str]]) -> dict[str, dict[str, list[dict[str, str]]]]:
    """label -> group_id -> rows; raises if a group spans two labels (breaks stratification)."""
    out: dict[str, dict[str, list[dict[str, str]]]] = {}
    label_of_group: dict[str, str] = {}
    for row in rows:
        gid, label = row["group_id"], row["label"]
        if label_of_group.setdefault(gid, label) != label:
            raise ValueError(f"group {gid} spans labels {label_of_group[gid]!r} and {label!r}")
        out.setdefault(label, {}).setdefault(gid, []).append(row)
    return out


def _assign_groups(
    groups: list[list[dict[str, str]]], targets: dict[str, float]
) -> dict[str, list[dict[str, str]]]:
    """Greedy, largest group first (ties keep the shuffled order): each group goes to the split
    with the largest *relative* deficit, so groups of every size spread over all splits in
    proportion (an absolute deficit would send every multi-image group to train), and small
    groups placed last fine-tune the ratios."""
    total = sum(len(g) for g in groups)
    want = {name: share * total for name, share in targets.items()}
    have = dict.fromkeys(targets, 0)
    out: dict[str, list[dict[str, str]]] = {name: [] for name in targets}
    for group in sorted(groups, key=len, reverse=True):
        name = max(targets, key=lambda s: ((want[s] - have[s]) / want[s], targets[s]))
        out[name].extend(group)
        have[name] += len(group)
    return out


def make_split_frames(
    rows: list[dict[str, str]], ratios: dict[str, float], seed: int
) -> dict[str, list[dict[str, str]]]:
    """Split rows into train/val/test: stratified by label, whole duplicate groups per split.

    Groups are shuffled per label with a seeded RNG, then assigned greedily, so each class gets
    (almost exactly) the requested ratios and a group never crosses splits (QR-02). Output rows
    are sorted by path, so the same seed and input always give byte-identical manifests (QR-01).
    """
    if set(ratios) != set(SPLITS) or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"ratios must cover {SPLITS} and sum to 1, got {ratios}")
    rng = random.Random(seed)
    out: dict[str, list[dict[str, str]]] = {name: [] for name in SPLITS}
    for _, by_group in sorted(_groups_by_label(rows).items()):
        groups = [by_group[g] for g in sorted(by_group)]
        rng.shuffle(groups)
        for name, part in _assign_groups(groups, ratios).items():
            out[name].extend(part)
    return {name: sorted(part, key=lambda r: r["path"]) for name, part in out.items()}


def stratified_group_subset(
    rows: list[dict[str, str]], fraction: float, seed: int
) -> list[dict[str, str]]:
    """SUBSET mode: about ``fraction`` of each class, whole groups only.

    Used on train/val only; the test split is never subsampled.
    Every class keeps at least one group.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    rng = random.Random(seed)
    picked: list[dict[str, str]] = []
    for _, by_group in sorted(_groups_by_label(rows).items()):
        groups = [by_group[g] for g in sorted(by_group)]
        rng.shuffle(groups)
        goal = fraction * sum(len(g) for g in groups)
        taken = 0
        for group in groups:
            if taken and taken + len(group) > goal + 0.5:
                continue
            picked.extend(group)
            taken += len(group)
            if taken >= goal:
                break
    return sorted(picked, key=lambda r: r["path"])


def write_manifest(path: Path, rows: list[dict[str, str]]) -> str:
    """Write a manifest CSV (LF line endings, fixed columns) and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha256_file(path)


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


# --------------------------------------------------------------------------------------------
# Phase 4: transforms, Dataset, DataLoader
# --------------------------------------------------------------------------------------------


def class_names(rows: list[dict[str, str]]) -> list[str]:
    """Sorted unique labels; the index in this list is the class id used by the model."""
    return sorted({r["label"] for r in rows})


class EvalTransform:
    """Validation/test/app transform: exactly the shared ``inference.preprocess`` (QR-04)."""

    def __init__(self, image_size: int) -> None:
        self.image_size = image_size

    def __call__(self, img: Image.Image) -> np.ndarray:
        return preprocess(img, self.image_size)


class TrainTransform:
    """Train-only augmentation (QR-02), then the same normalization as ``preprocess``.

    Each augmentation simulates a real variation; see
    ``configs/train.yaml`` -> ``augment`` and ``reports/figures/augmentation_examples.png``.
    """

    def __init__(self, image_size: int, aug: dict[str, Any], seed: int) -> None:
        self.pipeline = A.Compose(
            [
                A.RandomResizedCrop(
                    size=(image_size, image_size),
                    scale=tuple(aug["crop_scale"]),
                    ratio=tuple(aug["crop_ratio"]),
                ),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=aug["rotate_limit"], border_mode=cv2.BORDER_REPLICATE, p=0.5),
                A.ColorJitter(
                    brightness=aug["brightness"],
                    contrast=aug["contrast"],
                    saturation=aug["saturation"],
                    hue=aug["hue"],
                    p=aug["color_p"],
                ),
                A.GaussianBlur(blur_limit=(3, 5), p=aug["blur_p"]),
            ],
            seed=seed,
        )

    def reseed(self, seed: int) -> None:
        self.pipeline.set_random_seed(seed)

    def __call__(self, img: Image.Image) -> np.ndarray:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return normalize(self.pipeline(image=rgb)["image"])


Transform = EvalTransform | TrainTransform


class LeafDataset(Dataset[tuple[torch.Tensor, int]]):
    """Manifest rows -> (float32 tensor (3, H, W), class id). Paths are relative to ``root``."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        classes: list[str],
        transform: Transform,
        root: Path = Path("."),
    ) -> None:
        index = {name: i for i, name in enumerate(classes)}
        self.items = [(root / r["path"], index[r["label"]]) for r in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        path, label = self.items[i]
        with Image.open(path) as img:
            x = self.transform(img)
        return torch.from_numpy(x), label


def _seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker its own reproducible seed (QR-01).

    ``torch.initial_seed()`` inside a worker is base_seed + worker_id, where base_seed comes from
    the loader's seeded generator, so it differs per worker and per epoch but repeats across runs.
    """
    del worker_id
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    info = get_worker_info()
    if info is not None and isinstance(info.dataset, LeafDataset):
        transform = info.dataset.transform
        if isinstance(transform, TrainTransform):
            transform.reseed(seed)


def make_loader(
    dataset: LeafDataset, batch_size: int, shuffle: bool, num_workers: int, seed: int
) -> DataLoader[tuple[torch.Tensor, int]]:
    """Batches of (B, 3, H, W) float32 and (B,) int64. Shuffle only for train."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def select_field_samples(
    files_by_class: Mapping[str, Sequence[str]],
    label_map: Mapping[str, str],
    classes: Sequence[str],
    n_total: int,
    max_per_class: int,
    seed: int,
    exclude: Collection[str] = (),
) -> list[tuple[str, str, str]]:
    """Seeded, spread-out choice of field photos: ``(source_path, source_class, our_label)``.

    Round 1 takes one file from every mapped class (sorted order); later rounds take one more per
    class in a seeded class order, until ``n_total``. Files inside a class are shuffled with the
    seed, so nothing is hand-picked. Every mapped label must be one of our classes.
    ``exclude`` (documented non-photos) is removed after the shuffle, so an excluded file is
    replaced by the next seeded file of the same class and no other class changes.
    """
    unknown = sorted(set(label_map.values()) - set(classes))
    if unknown:
        raise ValueError(f"label_map targets unknown classes: {unknown}")
    rng = random.Random(seed)
    pools = {}
    for src in sorted(label_map):
        files = sorted(files_by_class.get(src, []))
        rng.shuffle(files)
        pools[src] = [f for f in files if f not in exclude]
    picked: list[tuple[str, str, str]] = []
    for round_ in range(max_per_class):
        order = sorted(pools) if round_ == 0 else rng.sample(sorted(pools), len(pools))
        for src in order:
            if len(picked) == n_total:
                return picked
            if round_ < len(pools[src]):
                picked.append((pools[src][round_], src, label_map[src]))
    return picked


def git_blob_sha1(data: bytes) -> str:
    """The id Git gives a file's content (``git hash-object``): lets a download be checked
    against the file listed in a pinned commit."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
