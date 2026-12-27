"""Phase 3: leakage-safe stratified group split -> data/processed/{train,val,test}.csv.

The test split is frozen after the first run (QR-03): its SHA-256 is stored in
``tests/data/frozen_test_manifest.sha256``. A later run that would produce a different test split
stops without writing anything; changing the test split needs a decision record.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from leafscan.config import load_config, seed_everything
from leafscan.data import (
    SPLITS,
    class_names,
    make_split_frames,
    read_index,
    sha256_file,
    write_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    split_cfg = cfg.raw["split"]
    out_dir = cfg.paths.processed_dir
    index_path = out_dir / "image_index.csv"

    rows = read_index(index_path)
    frames = make_split_frames(rows, split_cfg["ratios"], cfg.seed)

    frozen_file = Path(split_cfg["frozen_test_hash_file"])
    tmp_test = out_dir / "test.csv.new"
    new_test_hash = write_manifest(tmp_test, frames["test"])
    if frozen_file.exists():
        frozen = frozen_file.read_text().split()[0]
        if frozen != new_test_hash:
            tmp_test.unlink()
            raise SystemExit(
                f"refusing to change the frozen test split (QR-03): {frozen[:12]} != "
                f"{new_test_hash[:12]}. Write a decision record before re-freezing."
            )
    tmp_test.replace(out_dir / "test.csv")

    hashes = {"test": new_test_hash}
    for name in ("train", "val"):
        hashes[name] = write_manifest(out_dir / f"{name}.csv", frames[name])
    if not frozen_file.exists():
        frozen_file.parent.mkdir(parents=True, exist_ok=True)
        frozen_file.write_text(f"{new_test_hash}  data/processed/test.csv\n")
        print(f"froze test split: {frozen_file}")

    labels = class_names(rows)
    (out_dir / "classes.json").write_text(json.dumps(labels, indent=2) + "\n")
    per_class = {
        name: {label: Counter(r["label"] for r in frames[name])[label] for label in labels}
        for name in SPLITS
    }
    summary = {
        "seed": cfg.seed,
        "ratios": split_cfg["ratios"],
        "method": "stratified by label; whole duplicate groups per split (greedy deficit fill)",
        "source_index_sha256": sha256_file(index_path),
        "counts": {name: len(frames[name]) for name in SPLITS},
        "groups": {name: len({r["group_id"] for r in frames[name]}) for name in SPLITS},
        "manifest_sha256": hashes,
        "per_class": per_class,
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("counts", summary["counts"], "| test sha256", new_test_hash[:12])


if __name__ == "__main__":
    main()
