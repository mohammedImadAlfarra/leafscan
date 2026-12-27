"""One-time test-set evaluation of each condition (Phase 7) -> reports/metrics.json.

Order of guards: the test manifest hash must equal the frozen hash (QR-03); a condition that is
already in metrics.json is refused (the test split is evaluated once per condition); checkpoints
load only through the checksum-verified loader (QR-07); images go through the shared
``inference.preprocess`` via ``EvalTransform`` (QR-04). Temperature is fitted on validation only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from leafscan.config import load_config
from leafscan.data import EvalTransform, LeafDataset, make_loader, read_manifest, sha256_file
from leafscan.evaluate import (
    classification_metrics,
    confusion_counts,
    expected_calibration_error,
    fit_temperature,
    majority_class,
    nll,
    reliability_bins,
    softmax,
    top_confused_pairs,
)
from leafscan.model import model_from_checkpoint, sha256_bytes
from leafscan.train import predict

FROZEN_HASH = Path("tests/data/frozen_test_manifest.sha256")


def logits_for(
    model: torch.nn.Module, rows: list[dict[str, str]], classes: list[str], size: int, ecfg: Any
) -> tuple[np.ndarray, np.ndarray]:
    loader = make_loader(
        LeafDataset(rows, classes, EvalTransform(size)),
        ecfg["batch_size"],
        shuffle=False,
        num_workers=ecfg["num_workers"],
        seed=0,
    )
    y, logits, _ = predict(model, loader, torch.device("cpu"))
    return y, logits


def calibration(probs: np.ndarray, y: np.ndarray, n_bins: int) -> dict[str, Any]:
    return {
        "ece": expected_calibration_error(probs, y, n_bins),
        "bins": reliability_bins(probs, y, n_bins),
    }


def evaluate_model(
    cond: str,
    ckpt: Path,
    test_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    classes: list[str],
    ecfg: dict[str, Any],
    out: Path,
) -> dict[str, Any]:
    model, meta = model_from_checkpoint(ckpt)  # checksum first, weights_only=True (QR-07)
    if meta["classes"] != classes:
        raise ValueError(f"{cond}: checkpoint class list differs from classes.json")
    size, n_bins = meta["image_size"], ecfg["ece_bins"]
    y, logits = logits_for(model, test_rows, classes, size, ecfg)
    probs = softmax(logits)
    pred = probs.argmax(1)
    cm = confusion_counts(y, pred, len(classes))
    result: dict[str, Any] = {
        "checkpoint": str(ckpt),
        "checkpoint_sha256": sha256_bytes(ckpt),
        "mlflow_run_id": meta.get("mlflow_run_id"),
        "best_val_epoch": meta.get("epoch"),
        "image_size": size,
        "n_test": len(y),
        **classification_metrics(y, pred, classes),
        "top_confused_pairs": top_confused_pairs(cm, classes, ecfg["top_confused_pairs"]),
        "nll": nll(logits, y),
        "calibration": calibration(probs, y, n_bins),
        "ece_bins": n_bins,
    }
    np.save(out / f"confusion_{cond}.npy", cm)
    probs_t = None
    if cond in ecfg["temperature_scaling"]:
        y_val, val_logits = logits_for(model, val_rows, classes, size, ecfg)
        t = fit_temperature(val_logits, y_val)  # validation only
        probs_t = softmax(logits, t)
        result["temperature_scaling"] = {
            "temperature": t,
            "fitted_on": f"validation ({len(y_val)} images)",
            "val_nll_before": nll(val_logits, y_val),
            "val_nll_after": nll(val_logits, y_val, t),
            "test_nll_after": nll(logits, y, t),
            "calibration_after": calibration(probs_t, y, n_bins),
        }
    write_predictions(out / f"test_predictions_{cond}.csv", test_rows, classes, probs, probs_t)
    return result


def write_predictions(
    path: Path,
    rows: list[dict[str, str]],
    classes: list[str],
    probs: np.ndarray,
    probs_t: np.ndarray | None,
) -> None:
    """Per-image test predictions for error analysis and Phase 8 sampling."""
    top3 = np.argsort(-probs, axis=1)[:, :3]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "predicted", "confidence", "confidence_calibrated", "top3"])
        for i, row in enumerate(rows):
            p = int(top3[i, 0])
            w.writerow(
                [
                    row["path"],
                    row["label"],
                    classes[p],
                    f"{probs[i, p]:.6f}",
                    "" if probs_t is None else f"{probs_t[i, p]:.6f}",
                    "|".join(classes[j] for j in top3[i]),
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ecfg = yaml.safe_load(Path(args.eval_config).read_text())
    processed, reports = cfg.paths.processed_dir, cfg.paths.reports_dir

    frozen = FROZEN_HASH.read_text().split()[0]
    if sha256_file(processed / "test.csv") != frozen:  # QR-03, before anything is read
        raise RuntimeError("test manifest hash differs from the frozen hash: refusing to evaluate")

    metrics_path = reports / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    done = [c for c in ecfg["conditions"] if c in metrics]
    if done:
        raise RuntimeError(f"already evaluated on test (once per condition): {done}")

    classes: list[str] = json.loads((processed / "classes.json").read_text())
    label_of = {name: i for i, name in enumerate(classes)}
    test_rows = read_manifest(processed / "test.csv")
    val_rows = read_manifest(processed / "val.csv")
    out = reports / "eval"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    for cond in ecfg["conditions"]:
        if cond == "C0":
            train_labels = [label_of[r["label"]] for r in read_manifest(processed / "train.csv")]
            maj = majority_class(train_labels)
            y = [label_of[r["label"]] for r in test_rows]
            result = {
                "majority_class": classes[maj],
                "n_test": len(y),
                **classification_metrics(y, [maj] * len(y), classes),
            }
        else:
            ckpt = Path(ecfg["checkpoints"][cond])
            result = evaluate_model(cond, ckpt, test_rows, val_rows, classes, ecfg, out)
        result["test_manifest_sha256"] = frozen
        metrics[cond] = result
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")  # saved per condition
        print(
            f"{cond}: test macro-F1 {result['macro_f1']:.4f}  accuracy {result['accuracy']:.4f}"
            f"  n={result['n_test']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
