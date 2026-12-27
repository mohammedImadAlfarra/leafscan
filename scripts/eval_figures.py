"""Figures from the saved Phase 7 results (no model, no new test pass) -> reports/figures/.

- ``confusion_<cond>.png``: row-normalized confusion matrix (rows = true class).
- ``reliability_<cond>.png``: reliability diagram before / after temperature scaling.
- ``test_errors_<cond>.png``: misclassified TEST images (PlantVillage, CC0) of the top confused
  pairs, sampled with the seed (never hand-picked). Field photos are never drawn (DEC-013).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from leafscan.config import load_config


def short(name: str) -> str:
    crop, disease = name.split("___")
    return f"{crop.split('_')[0]}: {disease.replace('_', ' ')[:22]}"


def confusion_figure(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 12))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labels = [short(c) for c in classes]
    ax.set_xticks(range(len(classes)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), labels, fontsize=7)
    for i, j in zip(*np.nonzero(cm), strict=True):
        if i != j:
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6, color="crimson")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03, label="share of the true class (row)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def reliability_figure(result: dict[str, Any], cond: str, path: Path) -> None:
    panels = [("before (T = 1)", result["calibration"])]
    ts = result.get("temperature_scaling")
    if ts:
        panels.append(
            (f"after (T = {ts['temperature']:.3f}, fitted on val)", ts["calibration_after"])
        )
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False)
    for ax, (name, cal) in zip(axes[0], panels, strict=True):
        bins = [b for b in cal["bins"] if b["count"]]
        width = bins[0]["hi"] - bins[0]["lo"] if bins else 0.1
        ax.bar(
            [b["lo"] for b in bins],
            [b["accuracy"] for b in bins],
            width=width,
            align="edge",
            edgecolor="black",
            alpha=0.75,
            label="accuracy in bin",
        )
        ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
        ax.plot(
            [b["confidence"] for b in bins],
            [b["accuracy"] for b in bins],
            "o",
            color="crimson",
            markersize=3,
            label="(mean confidence, accuracy)",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("confidence")
        ax.set_ylabel("accuracy")
        ax.set_title(f"{cond} test, {name}\nECE = {cal['ece']:.4f}", fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def errors_figure(
    pred_csv: Path, pairs: list[dict[str, Any]], n_pairs: int, per_pair: int, seed: int, path: Path
) -> list[dict[str, str]]:
    rows = list(csv.DictReader(pred_csv.open()))
    rng = random.Random(seed)
    chosen: list[dict[str, str]] = []
    for pair in pairs[:n_pairs]:
        hits = [
            r for r in rows if r["label"] == pair["true"] and r["predicted"] == pair["predicted"]
        ]
        chosen += rng.sample(hits, min(per_pair, len(hits)))
    if not chosen:
        return chosen
    cols = per_pair
    fig, axes = plt.subplots(n_pairs, cols, figsize=(3 * cols, 3.3 * n_pairs), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, pair in enumerate(pairs[:n_pairs]):
        group = [
            r for r in chosen if r["label"] == pair["true"] and r["predicted"] == pair["predicted"]
        ]
        for j, r in enumerate(group):
            ax = axes[k, j]
            with Image.open(r["path"]) as img:
                ax.imshow(img.convert("RGB"))
            conf = r["confidence_calibrated"] or r["confidence"]
            ax.set_title(
                f"true {short(r['label'])}\npred {short(r['predicted'])}\nconf {float(conf):.2f}",
                fontsize=7,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--condition", default="C3")
    parser.add_argument("--error-pairs", type=int, default=4)
    parser.add_argument("--per-pair", type=int, default=4)
    args = parser.parse_args()
    cfg = load_config(args.config)
    reports, cond = cfg.paths.reports_dir, args.condition
    figures = reports / "figures"
    metrics = json.loads((reports / "metrics.json").read_text())
    classes: list[str] = json.loads((cfg.paths.processed_dir / "classes.json").read_text())
    result = metrics[cond]
    cm = np.load(reports / "eval" / f"confusion_{cond}.npy")
    confusion_figure(
        cm,
        classes,
        f"{cond} test confusion matrix (row-normalized; red = error counts)",
        figures / f"confusion_{cond}.png",
    )
    reliability_figure(result, cond, figures / f"reliability_{cond}.png")
    chosen = errors_figure(
        reports / "eval" / f"test_predictions_{cond}.csv",
        result["top_confused_pairs"],
        args.error_pairs,
        args.per_pair,
        cfg.seed,
        figures / f"test_errors_{cond}.png",
    )
    print(f"figures for {cond} -> {figures}; error examples: {len(chosen)}")
    for r in chosen:
        print(f"  {r['path']}  pred={r['predicted']}  conf={r['confidence']}")


if __name__ == "__main__":
    main()
