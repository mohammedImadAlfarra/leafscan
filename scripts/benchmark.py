"""CPU latency benchmark of C3: PyTorch vs ONNX fp32 vs INT8 (Phase 9, QR-10).

Output: reports/benchmark.json.

Same seeded validation inputs for every model, batch 1; warm-up runs untimed, >= 100 timed runs,
p50/p95, single thread and default threads. Records CPU model, cores, power source and versions.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml

from leafscan.benchmark import UNSTABLE_SPREAD, cpu_info, latency_ms, speedup, summarize
from leafscan.config import load_config
from leafscan.export import onnx_logits, onnx_session, seeded_images
from leafscan.model import model_from_checkpoint


def on_ac_power() -> bool | None:
    """Mains adapter state on Linux (power saving changes latency); None if unknown."""
    for p in Path("/sys/class/power_supply").glob("*/type"):
        if p.read_text().strip() == "Mains":
            return (p.parent / "online").read_text().strip() == "1"
    return None


def onnx_predictor(path: Path, threads: int | None) -> Callable[[np.ndarray], Any]:
    session = onnx_session(path, threads=threads)
    return lambda x: onnx_logits(session, x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--export-config", default="configs/export.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    xcfg = yaml.safe_load(Path(args.export_config).read_text())
    bcfg = xcfg["benchmark"]
    model, meta = model_from_checkpoint(Path(xcfg["checkpoint"]))
    _, batch = seeded_images(
        cfg.paths.processed_dir / "val.csv", bcfg["inputs"], cfg.seed + 1, meta["image_size"]
    )
    inputs = [x[None] for x in batch]
    default_torch_threads = torch.get_num_threads()

    def torch_predict(x: np.ndarray) -> Any:
        with torch.inference_mode():
            return model(torch.from_numpy(x))

    variants: dict[str, Path | None] = {"pytorch": None}
    for name, path in xcfg["outputs"].items():
        if Path(path).exists():
            variants[name] = Path(path)

    results: dict[str, Any] = {}
    speedups: dict[str, Any] = {}
    load_before = os.getloadavg()
    for threads in bcfg["threads"]:
        n = 1 if threads == 1 else None
        setting = "1_thread" if n == 1 else "default_threads"
        torch.set_num_threads(1 if n == 1 else default_torch_threads)
        reps: dict[str, list[dict[str, float]]] = {name: [] for name in variants}
        # Interleaved: every round times every model once, so background noise hits all of them.
        for _ in range(bcfg["repeats"]):
            for name, path in variants.items():
                predict = torch_predict if path is None else onnx_predictor(path, n)
                reps[name].append(latency_ms(predict, inputs, bcfg["warmup"], bcfg["runs"]))
        for name, rounds in reps.items():
            r = summarize(rounds)
            results.setdefault(name, {})[setting] = r
            print(
                f"{setting:16s} {name:13s} p50 {r['p50_ms']:7.2f} ms  p95 {r['p95_ms']:7.2f} ms  "
                f"(p95 range {r['p95_ms_range'][0]:.2f}-{r['p95_ms_range'][1]:.2f})"
                + ("" if r["stable"] else "  UNSTABLE")
            )
        s = speedup(results["pytorch"][setting], results["fp32"][setting])
        speedups[setting] = s
        print(f"{setting:16s} ONNX fp32 vs PyTorch: p50 {s['p50_ms']:.2f}x  p95 {s['p95_ms']:.2f}x")

    report = {
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": {**cpu_info(), "on_ac_power": on_ac_power(), "os": platform.platform()},
        "threads": {
            "torch_default": default_torch_threads,
            "onnxruntime_default": "library default (one per physical core)",
            "one_thread": "torch.set_num_threads(1); ORT intra_op=1, inter_op=1",
        },
        "versions": {"torch": torch.__version__, "onnxruntime": ort.__version__},
        "protocol": {
            **bcfg,
            "batch": 1,
            "inputs_from": "validation (seeded)",
            "order": "interleaved rounds",
        },
        "sizes_bytes": {
            "pytorch_checkpoint": Path(xcfg["checkpoint"]).stat().st_size,
            **{k: p.stat().st_size for k, p in variants.items() if p is not None},
        },
        "load_average_1m": {"before": load_before[0], "after": os.getloadavg()[0]},
        "unstable_if_p95_spread_above": UNSTABLE_SPREAD,
        "latency": results,
        "speedup_fp32_vs_pytorch": speedups,
    }
    out = cfg.paths.reports_dir / "benchmark.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    m = report["machine"]
    print(f"-> {out}  ({m['cpu_model']}, AC power: {m['on_ac_power']})")


if __name__ == "__main__":
    main()
