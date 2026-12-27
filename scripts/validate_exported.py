"""Choose the model to serve using VALIDATION only (Phase 9, DEC-016) -> reports/export_val.json.

Every variant (PyTorch C3, ONNX fp32, INT8 dynamic, INT8 static if built) predicts the same 8,155
validation images. An INT8 model is served only if it meets ALL targets against ONNX
fp32 (accuracy and macro-F1 within 1 point on validation, size >= 3x smaller, p95 >= 1.5x faster in
both thread settings, from ``reports/benchmark.json``); otherwise ONNX fp32 is served.
The test split is not read here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from leafscan.config import load_config
from leafscan.data import read_manifest
from leafscan.evaluate import classification_metrics
from leafscan.export import batched_logits, meets_targets, onnx_logits, onnx_session
from leafscan.model import model_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--export-config", default="configs/export.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    xcfg = yaml.safe_load(Path(args.export_config).read_text())
    reports = cfg.paths.reports_dir
    bench = json.loads((reports / "benchmark.json").read_text())

    model, meta = model_from_checkpoint(Path(xcfg["checkpoint"]))
    classes: list[str] = meta["classes"]
    index = {c: i for i, c in enumerate(classes)}
    rows = read_manifest(cfg.paths.processed_dir / "val.csv")
    y = np.array([index[r["label"]] for r in rows])

    def torch_predict(x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            out: np.ndarray = model(torch.from_numpy(x)).numpy()
        return out

    predictors: dict[str, Any] = {"pytorch": torch_predict}
    for name, path in xcfg["outputs"].items():
        if Path(path).exists():
            session = onnx_session(Path(path))
            predictors[name] = lambda x, s=session: onnx_logits(s, x)
    logits = batched_logits(
        predictors, [r["path"] for r in rows], meta["image_size"], xcfg["eval_batch"]
    )

    variants: dict[str, dict[str, Any]] = {}
    ref_pred = logits["pytorch"].argmax(1)
    for name, lg in logits.items():
        m = classification_metrics(y, lg.argmax(1), classes)
        variants[name] = {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "agreement_with_pytorch": float((lg.argmax(1) == ref_pred).mean()),
            "max_abs_logit_diff_vs_pytorch": float(np.abs(lg - logits["pytorch"]).max()),
            "bytes": bench["sizes_bytes"]["pytorch_checkpoint" if name == "pytorch" else name],
            "p95_ms": {s: v["p95_ms"] for s, v in bench["latency"][name].items()},
        }
        v = variants[name]
        print(
            f"{name:13s} val acc {v['accuracy']:.4f}  macro-F1 {v['macro_f1']:.4f}  "
            f"agree {v['agreement_with_pytorch']:.4f}  "
            f"max|dlogit| {v['max_abs_logit_diff_vs_pytorch']:.2e}"
        )

    base = variants[xcfg["selection_baseline"]]
    checks = {
        name: {
            "vs_onnx_fp32": meets_targets(variants[name], base, xcfg["targets"]),
            "vs_pytorch": meets_targets(variants[name], variants["pytorch"], xcfg["targets"]),
        }
        for name in variants
        if name.startswith("int8")
    }
    passing = [n for n, c in checks.items() if c["vs_onnx_fp32"]["all"]]
    serving = max(passing, key=lambda n: variants[n]["macro_f1"]) if passing else "fp32"
    report = {
        "split": "validation",
        "n_images": len(rows),
        "targets": xcfg["targets"],
        "variants": variants,
        "target_checks": checks,
        "serving": {"variant": serving, "path": xcfg["outputs"][serving]},
    }
    (reports / "export_val.json").write_text(json.dumps(report, indent=2) + "\n")
    for n, c in checks.items():
        failed = [k for k, ok in c["vs_onnx_fp32"].items() if not ok and k != "all"]
        print(f"{n}: meets all targets vs ONNX fp32: {c['vs_onnx_fp32']['all']}  failed: {failed}")
    print(f"serving -> {serving} ({xcfg['outputs'][serving]})")


if __name__ == "__main__":
    main()
