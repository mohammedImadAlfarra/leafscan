"""Phase 9 latency protocol (QR-10)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from leafscan.benchmark import MIN_RUNS, cpu_info, latency_ms, speedup, summarize


def test_qr10_01_warmup_untimed_runs_counted_both_thread_settings() -> None:
    calls: list[int] = []
    inputs = [np.full(1, k) for k in range(3)]
    r = latency_ms(lambda x: calls.append(int(x[0])), inputs, warmup=5, runs=MIN_RUNS)
    assert len(calls) == 5 + MIN_RUNS  # warm-up executed, but only `runs` are timed
    assert r["runs"] == MIN_RUNS and r["warmup"] == 5
    assert 0 <= r["min_ms"] <= r["p50_ms"] <= r["p95_ms"]
    assert calls[5:8] == [0, 1, 2]  # inputs are cycled in a fixed order
    cfg = yaml.safe_load(Path("configs/export.yaml").read_text())["benchmark"]
    assert cfg["runs"] >= MIN_RUNS and cfg["warmup"] > 0
    assert cfg["threads"] == [1, "default"]


def test_qr10_01_too_few_runs_refused() -> None:
    with pytest.raises(ValueError, match="at least 100"):
        latency_ms(lambda x: x, [np.zeros(1)], warmup=1, runs=10)


def _reps(*p95: float) -> list[dict[str, float]]:
    return [{"p50_ms": v / 2, "p95_ms": v} for v in p95]


def test_summary_reports_median_range_and_instability() -> None:
    steady, noisy = summarize(_reps(10.0, 11.0, 10.5)), summarize(_reps(10.0, 11.0, 30.0))
    assert steady["p95_ms"] == 10.5 and steady["p95_ms_range"] == [10.0, 11.0] and steady["stable"]
    assert noisy["p95_ms"] == 11.0 and noisy["p95_spread"] == 3.0 and not noisy["stable"]


def test_speedup_is_ratio_of_medians_with_per_round_range() -> None:
    s = speedup(summarize(_reps(20.0, 22.0, 24.0)), summarize(_reps(10.0, 11.0, 8.0)))
    assert s["p95_ms"] == pytest.approx(2.2) and s["p95_ms_range"] == pytest.approx([2.0, 3.0])


def test_cpu_info_is_recorded() -> None:
    info = cpu_info()
    assert info["cpu_model"] and info["logical_cores"]
