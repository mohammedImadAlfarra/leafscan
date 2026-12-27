"""ONE-TIME test evaluation of the exported models (Phase 9, QR-05-02).

Output: reports/metrics_exported.json.

Runs only after the served model was chosen on validation (`reports/export_val.json`), only if the
test manifest matches the frozen hash, and only once. PyTorch C3 is NOT re-evaluated: its test
numbers come from `reports/metrics.json` (Phase 7). Reports accuracy, macro-F1 and the drop vs C3.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from leafscan.config import load_config
from leafscan.data import read_manifest, sha256_file
from leafscan.evaluate import classification_metrics
from leafscan.export import (
    batched_logits,
    check_test_eval_allowed,
    drop_vs_reference,
    onnx_logits,
    onnx_session,
)
from leafscan.model import load_checkpoint

FROZEN_HASH = Path("tests/data/frozen_test_manifest.sha256")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--export-config", default="configs/export.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    xcfg = yaml.safe_load(Path(args.export_config).read_text())
    reports, processed = cfg.paths.reports_dir, cfg.paths.processed_dir
    out_json = reports / "metrics_exported.json"
    check_test_eval_allowed(
        out_json,
        reports / "export_val.json",
        sha256_file(processed / "test.csv"),
        FROZEN_HASH.read_text().split()[0],
    )

    c3 = json.loads((reports / "metrics.json").read_text())["C3"]
    meta = load_checkpoint(Path(xcfg["checkpoint"]))["meta"]  # checksum + weights_only (QR-07)
    classes: list[str] = meta["classes"]
    index = {c: i for i, c in enumerate(classes)}
    rows = read_manifest(processed / "test.csv")
    y = np.array([index[r["label"]] for r in rows])
    c3_pred = {
        r["path"]: r["predicted"]
        for r in csv.DictReader((reports / "eval" / "test_predictions_C3.csv").open())
    }
    ref = np.array([index[c3_pred[r["path"]]] for r in rows])

    predictors: dict[str, Any] = {}
    for name, path in xcfg["outputs"].items():
        if Path(path).exists():
            session = onnx_session(Path(path))
            predictors[name] = lambda x, s=session: onnx_logits(s, x)
    logits = batched_logits(
        predictors, [r["path"] for r in rows], meta["image_size"], xcfg["eval_batch"]
    )

    serving = json.loads((reports / "export_val.json").read_text())["serving"]
    result: dict[str, Any] = {
        "split": "test",
        "n_test": len(rows),
        "test_manifest_sha256": FROZEN_HASH.read_text().split()[0],
        "reference": {
            "model": "PyTorch C3 (reports/metrics.json)",
            "accuracy": c3["accuracy"],
            "macro_f1": c3["macro_f1"],
        },
        "serving": serving,
        "variants": {},
    }
    for name, lg in logits.items():
        pred = lg.argmax(1)
        m = classification_metrics(y, pred, classes)
        result["variants"][name] = {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "agreement_with_pytorch_c3": float((pred == ref).mean()),
            **drop_vs_reference(m, c3),
            "per_class": m["per_class"],
        }
        v = result["variants"][name]
        print(
            f"{name:13s} test acc {v['accuracy']:.4f}  macro-F1 {v['macro_f1']:.4f}  "
            f"drop {v['accuracy_drop_points']:+.2f} / {v['macro_f1_drop_points']:+.2f} points  "
            f"agree {v['agreement_with_pytorch_c3']:.4f}"
        )
    out_json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
