"""Download PlantVillage from Kaggle (D-01, DEC-006) and extract it into data/raw/<class>/.

Authentication is left entirely to the kaggle library (``~/.kaggle/access_token`` or the
``KAGGLE_API_TOKEN`` env var); this script never reads or prints the token (QR-09).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from leafscan.config import load_config
from leafscan.data import count_images, extract_class_images, sha256_file


def download(dataset: str, download_dir: Path) -> Path:
    """Download the dataset zip once; return its path (cached on re-runs)."""
    from kaggle.api.kaggle_api_extended import KaggleApi  # dev dependency, imported lazily

    zip_path = download_dir / f"{dataset.split('/')[-1]}.zip"
    if zip_path.exists():
        print(f"using cached archive {zip_path}")
        return zip_path
    download_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset, path=str(download_dir), unzip=False, quiet=False)
    if not zip_path.exists():
        raise FileNotFoundError(f"expected archive not found: {zip_path}")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg.raw["data"]
    exts = frozenset(data_cfg["image_exts"])

    zip_path = download(data_cfg["kaggle_dataset"], Path(data_cfg["download_dir"]))
    archive_sha = sha256_file(zip_path)
    extract_class_images(zip_path, cfg.paths.raw_dir, exts)
    counts = count_images(cfg.paths.raw_dir, exts)

    summary = {
        "dataset": data_cfg["kaggle_dataset"],
        "archive": zip_path.name,
        "archive_sha256": archive_sha,
        "num_classes": len(counts),
        "num_images": sum(counts.values()),
        "per_class": counts,
    }
    out = cfg.paths.raw_dir / "download_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"classes={summary['num_classes']} images={summary['num_images']} -> {out}")
    if summary["num_classes"] != data_cfg["num_classes"]:
        raise SystemExit(f"expected {data_cfg['num_classes']} classes, got {len(counts)}")


if __name__ == "__main__":
    main()
