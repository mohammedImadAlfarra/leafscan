"""CPU latency measurement (Phase 9, QR-10).

Protocol: the same fixed inputs for every model, batch 1; ``warmup`` untimed runs first (caches,
lazy allocation, thread pools), then ``runs`` timed runs (>= 100) with ``time.perf_counter``;
report p50 and p95. Each model is measured with 1 thread and with the default thread count.
"""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

MIN_RUNS = 100  # QR-10
UNSTABLE_SPREAD = 1.25  # slowest / fastest repeat p95 above this is reported as unstable


def latency_ms(
    predict: Callable[[np.ndarray], Any], inputs: Sequence[np.ndarray], warmup: int, runs: int
) -> dict[str, float]:
    """Time ``predict`` on ``inputs`` (cycled, one call per run); warm-up runs are never timed."""
    if runs < MIN_RUNS:
        raise ValueError(f"QR-10 needs at least {MIN_RUNS} timed runs, got {runs}")
    for k in range(warmup):
        predict(inputs[k % len(inputs)])
    times = np.empty(runs)
    for k in range(runs):
        x = inputs[k % len(inputs)]
        t0 = time.perf_counter()
        predict(x)
        times[k] = (time.perf_counter() - t0) * 1000.0
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "mean_ms": float(times.mean()),
        "min_ms": float(times.min()),
        "runs": runs,
        "warmup": warmup,
    }


def summarize(reps: list[dict[str, float]]) -> dict[str, Any]:
    """Median over repeats of p50/p95, their range, and whether p95 was stable across repeats."""
    out: dict[str, Any] = {"repeats": reps}
    for key in ("p50_ms", "p95_ms"):
        values = [r[key] for r in reps]
        out[key] = float(np.median(values))
        out[f"{key}_range"] = [min(values), max(values)]
    low, high = out["p95_ms_range"]
    out["p95_spread"] = high / low
    out["stable"] = out["p95_spread"] <= UNSTABLE_SPREAD
    return out


def speedup(slow: dict[str, Any], fast: dict[str, Any]) -> dict[str, Any]:
    """How many times faster ``fast`` is: ratio of the medians, and the range of per-repeat ratios
    (repeat k of both models ran in the same round, so they shared the same machine state)."""
    out: dict[str, Any] = {}
    for key in ("p50_ms", "p95_ms"):
        pairs = zip(slow["repeats"], fast["repeats"], strict=True)
        ratios = [a[key] / b[key] for a, b in pairs]
        out[key] = slow[key] / fast[key]
        out[f"{key}_range"] = [min(ratios), max(ratios)]
    return out


def cpu_info() -> dict[str, Any]:
    """CPU model and core counts from ``/proc/cpuinfo`` (Linux); numbers from different machines
    are never compared (QR-10)."""
    model, cores = platform.processor() or "unknown", set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        phys = ""
        for line in cpuinfo.read_text().splitlines():
            key, _, value = (part.strip() for part in line.partition(":"))
            if key == "model name":
                model = value
            elif key == "physical id":
                phys = value
            elif key == "core id":
                cores.add((phys, value))
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return {
        "cpu_model": model,
        "logical_cores": os.cpu_count(),
        "physical_cores": len(cores) or None,
        "scaling_governor": governor.read_text().strip() if governor.exists() else None,
    }
