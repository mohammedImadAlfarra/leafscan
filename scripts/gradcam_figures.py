"""Grad-CAM overlays for C3 on TEST images (Phase 8, DEC-015).

Per-image overlays -> reports/figures/gradcam/ (git-ignored, rebuilt by ``make gradcam``);
one gallery per group -> reports/figures/gradcam_<group>.png (committed);
sample list -> reports/gradcam.json.

Samples come from the saved one-time test predictions (no new metrics, nothing fitted): a seeded
random sample, correct and wrong predictions. Each file shows the image, the CAM of the predicted
class and, for wrong predictions, the CAM of the true class. Field photos are refused (DEC-013).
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
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from leafscan.config import load_config
from leafscan.data import read_manifest
from leafscan.evaluate import softmax
from leafscan.explain import (
    GROUPS,
    cam_leaf_share,
    check_not_field,
    grad_cam,
    leaf_mask,
    model_view,
    overlay,
    overlay_filename,
    rank_similarity,
    sample_test_rows,
    target_layer,
)
from leafscan.model import create_model, model_from_checkpoint, sha256_bytes


def short(name: str) -> str:
    crop, disease = name.split("___")
    return f"{crop.split('_')[0].rstrip(',')}: {disease.replace('_', ' ')[:20]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--explain-config", default="configs/explain.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ecfg = yaml.safe_load(Path(args.explain_config).read_text())
    reports, cond = cfg.paths.reports_dir, ecfg["condition"]
    out_dir = Path(ecfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tested = json.loads((reports / "metrics.json").read_text())[cond]
    ckpt = Path(ecfg["checkpoint"])
    if sha256_bytes(ckpt) != tested["checkpoint_sha256"]:
        raise RuntimeError("checkpoint differs from the one evaluated on test")
    model, meta = model_from_checkpoint(ckpt)  # checksum + weights_only (QR-07)
    classes: list[str] = meta["classes"]
    index = {c: i for i, c in enumerate(classes)}
    temperature = float(tested["temperature_scaling"]["temperature"])
    layer = target_layer(model, ecfg["target_layer"])

    test_paths = {r["path"] for r in read_manifest(cfg.paths.processed_dir / "test.csv")}
    pred_csv = reports / "eval" / f"test_predictions_{cond}.csv"
    rows = list(csv.DictReader(pred_csv.open()))
    groups = sample_test_rows(rows, ecfg["samples"], cfg.seed)
    mcfg = ecfg["leaf_mask"]
    random_model = None
    if ecfg.get("sanity_random_model"):
        torch.manual_seed(cfg.seed)
        random_model = create_model(meta["backbone"], len(classes), pretrained=False).eval()

    records: list[dict[str, Any]] = []
    masks: list[np.ndarray] = []
    for group in GROUPS:
        for idx, row in enumerate(groups[group]):
            path = Path(row["path"])
            check_not_field(path, cfg.paths.field_dir)
            if row["path"] not in test_paths:
                raise ValueError(f"{path} is not in the frozen test split")
            rgb, x = model_view(path, meta["image_size"])
            with torch.no_grad():
                logits = model(x).numpy()
            if classes[int(logits.argmax())] != row["predicted"]:
                raise RuntimeError(f"{path}: prediction differs from the saved test prediction")
            conf = float(softmax(logits, temperature).max())
            targets = [index[row["predicted"]]]
            if row["predicted"] != row["label"]:
                targets.append(index[row["label"]])  # also the true class
            cams = grad_cam(model, layer, x, targets)
            panels = [rgb] + [overlay(rgb, c, ecfg["overlay_alpha"]) for c in cams]
            name = overlay_filename(group, idx, row, conf)
            Image.fromarray(np.hstack(panels)).save(out_dir / name)
            mask = leaf_mask(rgb, mcfg["color_distance"], mcfg["border_px"])
            masks.append(
                np.hstack([rgb, np.repeat(mask[..., None] * 255, 3, axis=2).astype(np.uint8)])
            )
            rho = None
            if random_model is not None:
                rand_cam = grad_cam(
                    random_model, target_layer(random_model, ecfg["target_layer"]), x, targets[:1]
                )
                rho = rank_similarity(cams[0], rand_cam[0])
            records.append(
                {
                    "group": group,
                    "file": name,
                    "path": row["path"],
                    "label": row["label"],
                    "predicted": row["predicted"],
                    "confidence_calibrated": conf,
                    "cam_classes": [classes[t] for t in targets],
                    "leaf_area": float(mask.mean()),
                    "cam_on_leaf": cam_leaf_share(cams[0], mask),
                    "cam_on_leaf_true_class": cam_leaf_share(cams[1], mask)
                    if len(cams) > 1
                    else None,
                    "rank_corr_random_model": rho,
                }
            )
        gallery(out_dir, group, [r for r in records if r["group"] == group])

    summary = {
        "condition": cond,
        "checkpoint": str(ckpt),
        "checkpoint_sha256": tested["checkpoint_sha256"],
        "target_layer": ecfg["target_layer"],
        "seed": cfg.seed,
        "samples": ecfg["samples"],
        "source": str(pred_csv),
        "leaf_mask": mcfg,
        "groups": summarize(records, mcfg["valid_area"]),
        "images": records,
    }
    (reports / "gradcam.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_markdown(reports / "gradcam.md", summary)
    Image.fromarray(np.vstack(masks)).save(out_dir / "_test_leaf_masks.png")  # local check only
    mask_check_figure(
        cfg, mcfg, meta["image_size"], reports / "figures" / "gradcam_leaf_mask_check.png"
    )
    print(f"{len(records)} Grad-CAM overlays ({cond}, layer {ecfg['target_layer']}) -> {out_dir}")


def summarize(records: list[dict[str, Any]], valid: list[float]) -> dict[str, Any]:
    """Medians per group; the leaf share only over images whose mask looks valid."""
    out: dict[str, Any] = {}
    for group in GROUPS:
        rs = [r for r in records if r["group"] == group]
        ok = [r for r in rs if valid[0] <= r["leaf_area"] <= valid[1]]
        rhos = [r["rank_corr_random_model"] for r in rs if r["rank_corr_random_model"] is not None]
        out[group] = {
            "n": len(rs),
            "n_mask_valid": len(ok),
            "median_leaf_area": median([r["leaf_area"] for r in ok]),
            "median_cam_on_leaf": median([r["cam_on_leaf"] for r in ok]),
            "median_cam_on_leaf_true_class": median(
                [r["cam_on_leaf_true_class"] for r in ok if r["cam_on_leaf_true_class"] is not None]
            ),
            "median_rank_corr_random_model": median(rhos),
        }
    return out


def median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def write_markdown(path: Path, s: dict[str, Any]) -> None:
    def f(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.2f}"

    lines = [
        f"# Grad-CAM summary ({s['condition']}, target layer `{s['target_layer']}`)",
        "",
        "Generated by `scripts/gradcam_figures.py` (`make gradcam`) from `reports/gradcam.json`. "
        f"Test images only, seeded sample (seed {s['seed']}); no field photos (DEC-013). "
        "CAM on leaf = share of the CAM mass inside a heuristic leaf mask "
        "(`reports/figures/gradcam_leaf_mask_check.png`); an evenly spread CAM would score "
        "the leaf area. Random-model correlation = Spearman rank correlation between the CAM "
        "of C3 and the CAM of a randomly initialized EfficientNet-B0 for the same class "
        "(sanity check: near 0 means the map depends on the learned weights).",
        "",
        "| Group | Images | Valid masks | Median leaf area | Median CAM on leaf (pred) "
        "| Median CAM on leaf (true) | Median random-model corr. |",
        "|---|---|---|---|---|---|---|",
    ]
    for g, v in s["groups"].items():
        lines.append(
            f"| {g} | {v['n']} | {v['n_mask_valid']} | {f(v['median_leaf_area'])} "
            f"| {f(v['median_cam_on_leaf'])} | {f(v['median_cam_on_leaf_true_class'])} "
            f"| {f(v['median_rank_corr_random_model'])} |"
        )
    lines += [
        "",
        "## Per image",
        "",
        "| File | Leaf area | CAM on leaf | Random-model corr. |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {r['file']} | {r['leaf_area']:.2f} | {r['cam_on_leaf']:.2f} "
        f"| {f(r['rank_corr_random_model'])} |"
        for r in s["images"]
    ]
    path.write_text("\n".join(lines) + "\n")


def mask_check_figure(cfg: Any, mcfg: dict[str, Any], size: int, path: Path) -> None:
    """Seeded TRAIN images with their leaf mask: the heuristic is set and judged on train."""
    rows = read_manifest(cfg.paths.processed_dir / "train.csv")
    pick = random.Random(cfg.seed).sample(rows, mcfg["check_images"])
    fig, axes = plt.subplots(4, 8, figsize=(16, 8.4))
    for k, r in enumerate(pick):
        rgb, _ = model_view(Path(r["path"]), size)
        mask = leaf_mask(rgb, mcfg["color_distance"], mcfg["border_px"])
        a, b = axes.ravel()[2 * k], axes.ravel()[2 * k + 1]
        a.imshow(rgb)
        a.set_title(r["label"].replace("___", ": ")[:24], fontsize=6)
        b.imshow(mask, cmap="gray")
        b.set_title(f"mask, leaf area {mask.mean():.2f}", fontsize=6)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Leaf-mask heuristic on seeded TRAIN images (white = leaf)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def gallery(out_dir: Path, group: str, records: list[dict[str, Any]]) -> None:
    """One figure per group: CAM of the predicted class (and the true class when wrong)."""
    if not records:
        return
    n = len(records)
    cols = 4
    nrows = -(-n // cols)
    wide = group == "wrong"
    fig, axes = plt.subplots(
        nrows,
        cols,
        figsize=(cols * (5.2 if wide else 2.8), nrows * 3.3),
        squeeze=False,
        layout="constrained",  # keeps the second row's titles clear of the first row
    )
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), records, strict=False):
        img = np.asarray(Image.open(out_dir / r["file"]))
        ax.imshow(img[:, img.shape[0] :])  # drop the plain image, keep the overlay(s)
        cam_note = "\nleft: CAM pred, right: CAM true" if len(r["cam_classes"]) > 1 else ""
        ax.set_title(
            f"true {short(r['label'])}\npred {short(r['predicted'])} "
            f"({r['confidence_calibrated']:.2f}){cam_note}",
            fontsize=7,
        )
    fig.suptitle(f"C3 Grad-CAM, {group} test predictions (seeded sample)", fontsize=10)
    fig.savefig(out_dir.parent / f"gradcam_{group}.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
