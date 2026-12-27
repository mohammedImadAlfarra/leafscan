"""Download the field-check photos (D-04, DEC-013) from PlantDoc into data/field_samples/.

Only the selected files are fetched (not the whole repository), from one pinned commit. Each
download must match the Git blob id listed in that commit and decode as an image; otherwise the
script stops. Source URL, license note and any visible third-party mark are recorded per image in
``manifest.csv`` and ``README.md``. These photos are for the lab-vs-field check only: never for
training, tuning or fitting, and never shown in the README, the report or any figure (DEC-013).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml
from PIL import Image

from leafscan.config import load_config
from leafscan.data import git_blob_sha1, select_field_samples, sha256_file

TIMEOUT_S = 60


ALLOWED_PREFIXES = ("https://api.github.com/", "https://raw.githubusercontent.com/")


def fetch(url: str, max_bytes: int) -> bytes:
    if not url.startswith(ALLOWED_PREFIXES):
        raise ValueError(f"refusing to fetch {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "leafscan-field-check"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        data: bytes = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"file larger than {max_bytes} bytes: {url}")
    return data


def list_tree(repo: str, commit: str, folder: str) -> dict[str, dict[str, Any]]:
    """Blob entries under ``folder/`` at the pinned commit: path -> {sha, size}."""
    url = f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"
    tree = json.loads(fetch(url, 50_000_000))
    if tree.get("truncated"):
        raise RuntimeError("GitHub returned a truncated tree")
    return {
        e["path"]: e
        for e in tree["tree"]
        if e["type"] == "blob" and e["path"].startswith(f"{folder}/")
    }


def check_image(data: bytes) -> tuple[int, int]:
    """Decode fully (default pixel limit guards against decompression bombs); return (w, h)."""
    with Image.open(io.BytesIO(data)) as img:
        img.verify()
    with Image.open(io.BytesIO(data)) as img:
        rgb = img.convert("RGB")
        rgb.load()
        return rgb.size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--field-config", default="configs/field.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    fcfg = yaml.safe_load(Path(args.field_config).read_text())
    classes = json.loads((cfg.paths.processed_dir / "classes.json").read_text())
    repo, commit = fcfg["repo"], fcfg["commit"]

    entries = list_tree(repo, commit, fcfg["folder"])
    files_by_class: dict[str, list[str]] = {}
    for path in entries:
        files_by_class.setdefault(path.split("/")[1], []).append(path)
    picked = select_field_samples(
        files_by_class,
        fcfg["label_map"],
        classes,
        fcfg["n_total"],
        fcfg["max_per_class"],
        cfg.seed,
        exclude=fcfg.get("exclude", {}),
    )

    stale = set(fcfg.get("visible_marks", {})) - {path for path, _, _ in picked}
    if stale:
        raise ValueError(f"visible_marks lists files that were not selected: {sorted(stale)}")

    out_dir: Path = cfg.paths.field_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (path, src_class, label) in enumerate(picked, start=1):
        name = f"field_{i:02d}.jpg"
        raw_url = f"https://raw.githubusercontent.com/{repo}/{commit}/{quote(path)}"
        data = fetch(raw_url, fcfg["max_bytes"])
        if git_blob_sha1(data) != entries[path]["sha"]:
            raise ValueError(f"content does not match the pinned commit: {path}")
        width, height = check_image(data)
        (out_dir / name).write_bytes(data)
        rows.append(
            {
                "file": name,
                "label": label,
                "plantdoc_class": src_class,
                "source_url": f"https://github.com/{repo}/blob/{commit}/{quote(path)}",
                "license": fcfg["image_license_note"],
                "visible_mark": fcfg.get("visible_marks", {}).get(path, "none seen"),
                "width": width,
                "height": height,
                "sha256": sha256_file(out_dir / name),
            }
        )
        print(f"{name}  {label:<55} <- {src_class}  {width}x{height}", flush=True)

    with (out_dir / "manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_readme(out_dir / "README.md", rows, fcfg)
    print(f"{len(rows)} photos, {len({r['label'] for r in rows})} classes -> {out_dir}")


def write_readme(path: Path, rows: list[dict[str, Any]], fcfg: dict[str, Any]) -> None:
    lines = [
        "# Field-check photos (D-04, DEC-013)",
        "",
        "Real-world leaf photos for the lab-vs-field check (`reports/field_check.md`).",
        "**Never used for training, tuning, threshold or temperature fitting. Never shown in the "
        "README, the report or any figure: only aggregate numbers are published (DEC-013).**",
        "",
        f"- Source: {fcfg['source']}, repository `{fcfg['repo']}`, commit `{fcfg['commit']}`, "
        f"folder `{fcfg['folder']}/`.",
        f"- License: the dataset is distributed under {fcfg['license']} ({fcfg['license_url']}); "
        "attribution: Singh, Jain, Jain, Kayal, Kumawat, Batra (2020). The PlantDoc authors "
        "describe the images as annotated internet-scraped photos, so the original rights of each "
        "photo are unverified. Photos with a visible watermark or credit are flagged below.",
        "- Selection: seeded round-robin over the mapped classes (`select_field_samples`), no "
        "hand-picking. Label mapping, exclusions and marks: `configs/field.yaml`.",
        "- Rebuild: `make field-samples` (images are git-ignored; `manifest.csv` holds SHA-256 "
        "per file).",
        "",
        "| File | Our label | PlantDoc class | Source | License | Visible mark |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['file']} | `{r['label']}` | {r['plantdoc_class']} | [link]({r['source_url']}) "
        f"| {r['license']} | {r['visible_mark']} |"
        for r in rows
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
