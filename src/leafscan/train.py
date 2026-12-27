"""Training for conditions C0-C3.

Selection and early stopping use validation macro-F1 only; the test split is never read here
(QR-03). Every run logs its full config, per-epoch metrics and checkpoint checksum to MLflow.

Usage: ``python -m leafscan.train --condition C1 --fraction 0.1``
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import tempfile
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from leafscan.config import Config, load_config, seed_everything
from leafscan.data import (
    EvalTransform,
    LeafDataset,
    TrainTransform,
    make_loader,
    read_manifest,
    stratified_group_subset,
)
from leafscan.evaluate import classification_metrics, majority_class
from leafscan.model import (
    classifier_parameters,
    count_parameters,
    create_model,
    load_checkpoint,
    save_checkpoint,
    save_state,
    set_train_mode,
    set_trainable_blocks,
)


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Nested config -> flat ``a.b.c`` keys for MLflow params."""
    out: dict[str, str] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        else:
            out[name] = str(value)
    return out


def lr_lambda(warmup_steps: int, total_steps: int) -> Any:
    """Linear warmup to the base LR, then cosine decay to 0 (per optimizer step)."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return factor


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader[tuple[torch.Tensor, int]], device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    """(y_true, logits, mean cross-entropy) over a loader, model in eval mode."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    ys, outs, loss_sum = [], [], 0.0
    for x, y in loader:
        logits = model(x.to(device))
        loss_sum += float(criterion(logits, y.to(device)))
        ys.append(y.numpy())
        outs.append(logits.float().cpu().numpy())
    y_true = np.concatenate(ys)
    return y_true, np.concatenate(outs), loss_sum / len(y_true)


def _curves_figure(history: list[dict[str, float]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], label="val")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("cross-entropy")
    ax1.legend()
    ax2.plot(epochs, [h["val_macro_f1"] for h in history], label="val macro-F1")
    ax2.plot(epochs, [h["val_accuracy"] for h in history], label="val accuracy")
    ax2.set_xlabel("epoch")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def train(
    cfg: Config,
    condition: str,
    fraction: float | None = None,
    image_size: int | None = None,
    epochs: int | None = None,
    run_name: str | None = None,
    work_dir: Path | None = None,
    resume: bool = False,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """Train one condition and return a summary (also logged to MLflow).

    ``work_dir``: where a ``<run_name>-last.pt`` state is saved after every epoch (e.g. Google
    Drive on Colab); with ``resume=True`` training continues from it.
    ``stop_after``: end this session after that many epochs (resume later), e.g. before a Colab
    time limit.
    """
    seed_everything(cfg.seed)
    tcfg = cfg.raw["train"]
    cond = tcfg["conditions"][condition]
    size = image_size or cfg.raw["input"]["image_size"]
    n_epochs = epochs or cond.get("epochs") or tcfg["epochs"]  # CLI > condition > default
    processed = cfg.paths.processed_dir
    classes: list[str] = json.loads((processed / "classes.json").read_text())

    train_rows = read_manifest(processed / "train.csv")
    val_rows = read_manifest(processed / "val.csv")
    if fraction is not None:
        train_rows = stratified_group_subset(train_rows, fraction, cfg.seed)
        val_rows = stratified_group_subset(val_rows, fraction, cfg.seed)
    mode = f"SUBSET{fraction}" if fraction is not None else "FULL"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_name = run_name or f"{condition}-{size}px-{mode}-{stamp}"

    resolved = copy.deepcopy(cfg.raw)
    resolved["run"] = {"condition": condition, "image_size": size, "epochs": n_epochs, "mode": mode}
    config_text = yaml.safe_dump(resolved, sort_keys=True)
    config_sha = hashlib.sha256(config_text.encode()).hexdigest()

    mlcfg = cfg.raw["mlflow"]
    mlflow.set_tracking_uri(mlcfg["tracking_uri"])
    experiment = f"leafscan-{condition}"
    if mlflow.get_experiment_by_name(experiment) is None:
        artifact_root = Path(mlcfg["artifact_root"]).resolve() / experiment
        mlflow.create_experiment(experiment, artifact_location=artifact_root.as_uri())
    mlflow.set_experiment(experiment)

    lcfg = cfg.raw["loader"]
    val_loader = make_loader(
        LeafDataset(val_rows, classes, EvalTransform(size)),
        lcfg["batch_size"],
        shuffle=False,
        num_workers=lcfg["num_workers"],
        seed=cfg.seed,
    )

    last_path = (work_dir / f"{run_name}-last.pt") if work_dir else None
    state: dict[str, Any] | None = None
    if resume:
        if last_path is None or not last_path.exists():
            raise FileNotFoundError(f"nothing to resume: {last_path}")
        state = load_checkpoint(last_path)  # checksum + weights_only (QR-07)
        if state["config_sha256"] != config_sha:
            raise ValueError("config changed since the saved state; refusing to resume")

    run_id = state["mlflow_run_id"] if state else None
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else run_name) as run:
        if state is None:
            mlflow.log_params(flatten(resolved))
            mlflow.log_params({"n_train": len(train_rows), "n_val": len(val_rows)})
            mlflow.log_text(config_text, "config.yaml")

        if cond["backbone"] is None:  # C0: majority class, no training
            label_of = {name: i for i, name in enumerate(classes)}
            majority = majority_class([label_of[r["label"]] for r in train_rows])
            y_c0 = [label_of[r["label"]] for r in val_rows]
            metrics = classification_metrics(y_c0, [majority] * len(y_c0), classes)
            mlflow.log_metrics(
                {"best_val_macro_f1": metrics["macro_f1"], "best_val_accuracy": metrics["accuracy"]}
            )
            return {
                "run_name": run_name,
                "condition": condition,
                "majority_class": classes[majority],
                "val_accuracy": metrics["accuracy"],
                "val_macro_f1": metrics["macro_f1"],
            }
        n_blocks = cond.get("trainable_blocks")
        if n_blocks is None:
            raise ValueError(f"{condition}: unfreezing strategy is open decision D-03 (Phase 6)")
        head_warmup = int(cond.get("head_warmup_epochs", 0)) if n_blocks else 0

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = create_model(
            cond["backbone"], len(classes), pretrained=cond.get("pretrained", True)
        )
        set_trainable_blocks(model, 0 if head_warmup else n_blocks)
        model.to(device)
        trainable, total = count_parameters(model)

        train_loader = make_loader(
            LeafDataset(train_rows, classes, TrainTransform(size, cfg.raw["augment"], cfg.seed)),
            lcfg["batch_size"],
            shuffle=True,
            num_workers=lcfg["num_workers"],
            seed=cfg.seed,
        )
        # Two parameter groups from the start: frozen parameters get no gradient, so AdamW skips
        # them until they are unfrozen. Backbone LR = head LR x backbone_lr_mult (discriminative).
        head_ids = {id(p) for p in classifier_parameters(model)}
        head = [p for p in model.parameters() if id(p) in head_ids]
        body = [p for p in model.parameters() if id(p) not in head_ids]
        lr = tcfg["lr"]
        optimizer = torch.optim.AdamW(
            [
                {"params": head, "lr": lr},
                {"params": body, "lr": lr * float(cond.get("backbone_lr_mult", 0.1))},
            ],
            weight_decay=tcfg["weight_decay"],
        )
        steps_per_epoch = len(train_loader)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda(tcfg["warmup_epochs"] * steps_per_epoch, n_epochs * steps_per_epoch),
        )
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        criterion = nn.CrossEntropyLoss()

        ckpt_path = cfg.paths.models_dir / f"{run_name}.pt"
        best: dict[str, Any] = {"val_macro_f1": -1.0, "epoch": 0, "sha256": ""}
        history: list[dict[str, float]] = []
        stale = 0
        start_epoch = 1
        elapsed_before = 0.0
        if state is not None:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            best, history, stale = state["best"], state["history"], state["stale"]
            start_epoch, elapsed_before = state["epoch"] + 1, state["train_seconds"]
            print(f"[{run_name}] resumed after epoch {state['epoch']}", flush=True)
        t_start = time.perf_counter()
        for epoch in range(start_epoch, n_epochs + 1):
            t_epoch = time.perf_counter()
            set_trainable_blocks(model, 0 if epoch <= head_warmup else n_blocks)
            trainable, total = count_parameters(model)
            set_train_mode(model)
            loss_sum, seen = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                loss_sum += float(loss.detach()) * len(y)
                seen += len(y)
            y_val, logits, val_loss = predict(model, val_loader, device)
            metrics = classification_metrics(y_val, logits.argmax(1), classes)
            row = {
                "epoch": epoch,
                "train_loss": loss_sum / seen,
                "val_loss": val_loss,
                "val_accuracy": metrics["accuracy"],
                "val_macro_f1": metrics["macro_f1"],
                "lr": scheduler.get_last_lr()[0],
                "epoch_seconds": time.perf_counter() - t_epoch,
            }
            row["params_trainable"] = trainable
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            print(
                f"[{run_name}] epoch {epoch}/{n_epochs} train_loss={row['train_loss']:.4f} "
                f"val_loss={val_loss:.4f} val_acc={metrics['accuracy']:.4f} "
                f"val_macro_f1={metrics['macro_f1']:.4f} ({row['epoch_seconds']:.0f}s)",
                flush=True,
            )
            if metrics["macro_f1"] > best["val_macro_f1"] + tcfg["min_delta"]:
                meta = {
                    "condition": condition,
                    "backbone": cond["backbone"],
                    "classes": classes,
                    "image_size": size,
                    "epoch": epoch,
                    "val_macro_f1": metrics["macro_f1"],
                    "config_sha256": config_sha,
                    "mlflow_run_id": run.info.run_id,
                }
                sha = save_checkpoint(ckpt_path, model, meta)
                best = {
                    "val_macro_f1": metrics["macro_f1"],
                    "val_accuracy": metrics["accuracy"],
                    "epoch": epoch,
                    "sha256": sha,
                    "per_class": metrics["per_class"],
                }
                stale = 0
            else:
                stale += 1
            if last_path is not None:
                save_state(
                    last_path,
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                        "epoch": epoch,
                        "best": best,
                        "history": history,
                        "stale": stale,
                        "train_seconds": elapsed_before + time.perf_counter() - t_start,
                        "config_sha256": config_sha,
                        "mlflow_run_id": run.info.run_id,
                    },
                )
            if stale >= tcfg["early_stopping_patience"]:
                print(f"[{run_name}] early stop at epoch {epoch}", flush=True)
                break
            if stop_after is not None and epoch - start_epoch + 1 >= stop_after:
                print(
                    f"[{run_name}] stopping after epoch {epoch}; resume with --resume", flush=True
                )
                break

        train_seconds = elapsed_before + time.perf_counter() - t_start
        mlflow.log_params({"params_total": total})
        mlflow.log_metrics(
            {
                "best_val_macro_f1": best["val_macro_f1"],
                "best_val_accuracy": best["val_accuracy"],
                "best_epoch": best["epoch"],
                "train_seconds": train_seconds,
            }
        )
        mlflow.set_tags({"checkpoint": str(ckpt_path), "checkpoint_sha256": best["sha256"]})
        with tempfile.TemporaryDirectory() as tmp:
            curves = Path(tmp) / "curves.png"
            _curves_figure(history, curves)
            mlflow.log_artifact(str(curves))
            per_class = Path(tmp) / "val_per_class.json"
            per_class.write_text(json.dumps(best["per_class"], indent=2))
            mlflow.log_artifact(str(per_class))
            hist = Path(tmp) / "history.json"
            hist.write_text(json.dumps(history, indent=2))
            mlflow.log_artifact(str(hist))

    return {
        "run_name": run_name,
        "condition": condition,
        "mode": mode,
        "image_size": size,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "params_trainable": trainable,
        "params_total": total,
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "val_accuracy": best["val_accuracy"],
        "val_macro_f1": best["val_macro_f1"],
        "train_seconds": round(train_seconds, 1),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": best["sha256"],
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--condition", required=True, choices=["C0", "C1", "C2", "C3"])
    parser.add_argument("--fraction", type=float, default=None, help="SUBSET mode, e.g. 0.1")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--summary-out", default=None, help="write the summary JSON here")
    parser.add_argument("--work-dir", default=None, help="save <run>-last.pt here every epoch")
    parser.add_argument("--resume", action="store_true", help="continue from <run>-last.pt")
    parser.add_argument("--models-dir", default=None, help="override paths.models_dir")
    parser.add_argument("--stop-after", type=int, default=None, help="epochs in this session")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.models_dir:
        cfg = replace(cfg, paths=replace(cfg.paths, models_dir=Path(args.models_dir)))
    summary = train(
        cfg,
        args.condition,
        fraction=args.fraction,
        image_size=args.image_size,
        epochs=args.epochs,
        run_name=args.run_name,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        resume=args.resume,
        stop_after=args.stop_after,
    )
    text = json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2)
    print(text)
    if args.summary_out:
        Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_out).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
