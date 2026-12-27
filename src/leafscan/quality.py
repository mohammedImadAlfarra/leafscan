"""Image quality checks: corrupt files, exact and perceptual duplicates, duplicate groups.

Phase 2. Feeds the leakage-safe split (QR-02).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ImageRecord:
    path: str  # relative to the raw dir's parent's parent (repo root when run from there)
    label: str
    sha256: str
    phash: str  # hex string (hash_size**2 bits); empty when the image could not be decoded
    width: int
    height: int
    mode: str
    format: str
    error: str  # empty when the image decoded fine

    def as_row(self) -> dict[str, str | int]:
        return asdict(self)


def inspect_image(path: Path, label: str, hash_size: int) -> ImageRecord:
    """Hash the raw bytes, then fully decode the image and compute its pHash.

    Never raises for a bad image: the failure is returned in ``error``, so one corrupt file
    cannot stop the scan.
    """
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(path) as probe:
            probe.verify()  # structural check; the object is unusable afterwards
        with Image.open(path) as img:
            img.load()  # full decode catches truncated data that verify() misses
            size, mode, fmt = img.size, img.mode, img.format or ""
            phash = str(imagehash.phash(img.convert("RGB"), hash_size=hash_size))
    except Exception as exc:  # any decoder error means "corrupt" for our purpose
        return ImageRecord(str(path), label, sha, "", 0, 0, "", "", f"{type(exc).__name__}: {exc}")
    return ImageRecord(str(path), label, sha, phash, size[0], size[1], mode, fmt, "")


def _inspect(args: tuple[Path, str, int]) -> ImageRecord:
    return inspect_image(*args)


def scan_images(
    raw_dir: Path, image_exts: frozenset[str], hash_size: int, workers: int
) -> list[ImageRecord]:
    """Inspect every image under ``raw_dir/<class>/``; sorted by path for a stable order."""
    jobs = [
        (f, folder.name, hash_size)
        for folder in sorted(p for p in raw_dir.iterdir() if p.is_dir())
        for f in sorted(folder.iterdir())
        if f.suffix.lower() in image_exts
    ]
    if workers <= 1:
        return [_inspect(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_inspect, jobs, chunksize=256))


def phash_to_words(hashes: Sequence[str]) -> np.ndarray:
    """Hex pHash strings -> (n, words) uint64 array; Hamming distance = sum of popcount(a XOR b)."""
    n_hex = len(hashes[0])
    if n_hex % 16 or any(len(h) != n_hex for h in hashes):
        raise ValueError("all hashes must have the same length, a multiple of 64 bits")
    return np.array(
        [[int(h[k : k + 16], 16) for k in range(0, n_hex, 16)] for h in hashes], dtype=np.uint64
    )


def near_duplicate_pairs(
    words: np.ndarray,
    labels: Sequence[str],
    threshold: int,
    same_label_only: bool = True,
    block: int = 256,
) -> list[tuple[int, int, int]]:
    """All pairs (i, j, d) with i < j and Hamming distance d <= threshold (same label by default).

    Exact all-pairs comparison in blocks (about 1.5e9 pairs for PlantVillage, under a minute).
    Pairs across labels are never linked: on lab images with plain backgrounds they were all
    different leaves when inspected (see reports/data_quality.md); exact cross-label copies are
    caught separately by SHA-256.
    """
    n = len(words)
    label_ids = np.unique(np.asarray(labels), return_inverse=True)[1]
    pairs: list[tuple[int, int, int]] = []
    for start in range(0, n, block):
        stop = min(start + block, n)
        dist = np.zeros((stop - start, n), dtype=np.uint16)
        for w in range(words.shape[1]):
            dist += np.bitwise_count(words[start:stop, w, None] ^ words[None, :, w])
        close = dist <= threshold
        if same_label_only:
            close &= label_ids[start:stop, None] == label_ids[None, :]
        ii, jj = np.nonzero(close)
        for i, j in zip(ii + start, jj, strict=True):
            if i < j:
                pairs.append((int(i), int(j), int(dist[i - start, j])))
    return pairs


class UnionFind:
    """Disjoint sets with path halving; merges indices that are duplicates of each other."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def duplicate_groups(
    n: int, sha256s: Sequence[str], pairs: Iterable[tuple[int, int, int]]
) -> list[int]:
    """Group id per image: connected components over exact (same SHA-256) and near pairs.

    The id is the smallest index in the group, so it is stable for a fixed sorted input.
    """
    uf = UnionFind(n)
    first_by_sha: dict[str, int] = {}
    for i, sha in enumerate(sha256s):
        if sha in first_by_sha:
            uf.union(first_by_sha[sha], i)
        else:
            first_by_sha[sha] = i
    for i, j, _ in pairs:
        uf.union(i, j)
    return [uf.find(i) for i in range(n)]


def exclusion_reasons(records: Sequence[ImageRecord], manual: dict[str, str]) -> list[str]:
    """Why each image is excluded from the splits ("" = kept). Raw files are never deleted.

    - decode error -> corrupt
    - listed in config ``manual_exclude`` -> the recorded reason
    - same bytes under two labels -> label conflict (all copies)
    - same bytes under one label -> keep the first path, exclude the other copies
    """
    reasons = [""] * len(records)
    by_sha: dict[str, list[int]] = {}
    for i, rec in enumerate(records):
        if rec.error:
            reasons[i] = f"corrupt: {rec.error}"
        elif rec.path in manual:
            reasons[i] = f"manual: {manual[rec.path]}"
        else:
            by_sha.setdefault(rec.sha256, []).append(i)
    for idxs in by_sha.values():
        if len({records[i].label for i in idxs}) > 1:
            for i in idxs:
                reasons[i] = "label conflict: identical bytes under different labels"
        else:
            for i in idxs[1:]:
                reasons[i] = f"exact duplicate: same bytes as {records[idxs[0]].path}"
    return reasons
