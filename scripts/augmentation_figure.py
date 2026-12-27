"""Phase 4: what the train-only augmentation does -> reports/figures/augmentation_examples.png"""

from __future__ import annotations

import argparse
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from leafscan.config import load_config, seed_everything
from leafscan.data import EvalTransform, TrainTransform, read_manifest
from leafscan.inference import IMAGENET_MEAN, IMAGENET_STD


def to_display(chw: np.ndarray) -> np.ndarray:
    """Undo normalization so a model input can be shown as an image."""
    return np.clip(chw.transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--variants", type=int, default=6)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    size = cfg.raw["input"]["image_size"]
    train_tf = TrainTransform(size, cfg.raw["augment"], cfg.seed)
    eval_tf = EvalTransform(size)

    rows = read_manifest(cfg.paths.processed_dir / "train.csv")
    picks = random.Random(cfg.seed).sample(rows, args.images)
    cols = args.variants + 2
    fig, axes = plt.subplots(args.images, cols, figsize=(1.6 * cols, 1.8 * args.images))
    for row_axes, row in zip(axes, picks, strict=True):
        with Image.open(row["path"]) as img:
            original = np.asarray(img.convert("RGB"))
            shown = [original, to_display(eval_tf(img))]
            shown += [to_display(train_tf(img)) for _ in range(args.variants)]
        titles = ["original 256", f"eval {size}"] + [
            f"train aug {k + 1}" for k in range(args.variants)
        ]
        for ax, pic, title in zip(row_axes, shown, titles, strict=True):
            ax.imshow(pic)
            ax.set_title(title, fontsize=6)
            ax.axis("off")
        row_axes[0].text(0, -40, row["label"], fontsize=6)
    fig.tight_layout()
    out = cfg.paths.reports_dir / "figures" / "augmentation_examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
