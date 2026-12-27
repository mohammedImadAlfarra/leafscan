"""QR-08: every number in README.md must come from a file in reports/.

Two checks. (1) Each claim below is rendered from the report files and must appear in
the text. (2) Every other number must be listed in ``NOT_MEASURED`` (versions, ports, input sizes),
so a new or edited number without a source fails. Also refuses wording that is not true yet.
Run with ``make readme-check``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> Any:
    return json.loads((ROOT / "reports" / name).read_text())


def quality(item: str) -> str:
    text = (ROOT / "reports/data_quality.md").read_text()
    found = re.search(rf"^\| {re.escape(item)} \| (.+?) \|$", text, re.M)
    if not found:
        raise KeyError(item)
    return found[1]


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}%"


def mb(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:.2f}"


def claims() -> list[str]:
    """Text snippets with their numbers filled in from reports/."""
    m, exported, val = load("metrics.json"), load("metrics_exported.json"), load("export_val.json")
    bench, diag, api = load("benchmark.json"), load("int8_diagnosis.json"), load("api_latency.json")
    files, cleaned = load("export.json")["files"], load("onnx_metadata.json")["files"]["predict"]
    box, field, eda = load("container.json"), load("field_check.json"), load("eda_summary.json")
    cam, gradcam = load("cam_parity.json"), load("gradcam.json")
    c0, c1, c3 = m["C0"], m["C1"], m["C3"]
    f = field["summary"]
    n, photos = f"{c3['n_test']:,}", f["n_photos"]
    lab, wild = pct(c3["accuracy"]), pct(f["top1_hit_rate"], 1)
    wrong = [p for p in field["photos"] if not p["top1"]]
    sure = sum(p["confidence_calibrated"] >= 0.90 for p in wrong)
    speed = bench["speedup_fp32_vs_pytorch"]
    x1, xn = (f"{speed[t]['p95_ms']:.2f}x" for t in ("1_thread", "default_threads"))
    grouped = re.fullmatch(r"(\d+) covering (\d+) images", quality("Duplicate groups (size > 1)"))
    assert grouped
    ok = gradcam["groups"]["correct"]
    weakest = min(c3["per_class"].items(), key=lambda kv: kv[1]["f1"])
    assert weakest[0].startswith("Corn_(maize)___Cercospora")
    background = eda["background_only"]
    small, large = api["results"]["plantvillage_256px"], api["results"]["phone_like_12mp"]
    limits = box["limits"]
    assert (limits["memory"], limits["memory-swap"], limits["cpus"]) == ("512m", "512m", "0.1")
    kept = quality("Images kept for splitting")

    def row(label: str, key: str) -> str:
        v = val["variants"][key]
        lat = bench["latency"][key]
        a, b = (f"{lat[t]['p95_ms']:.2f}" for t in ("1_thread", "default_threads"))
        source = exported["reference"] if key == "pytorch" else exported["variants"][key]
        if key == "fp32":
            a, b = f"**{a}**", f"**{b}**"
        # The served file lost its debug text after the measurements (DEC-020).
        size = files["fp32"]["bytes"] if key == "fp32" else v["bytes"]
        cells = [label, mb(size), pct(v["accuracy"]), pct(source["accuracy"]), a, b]
        return "| " + " | ".join(cells) + " |"

    def diagnosis(label: str, key: str) -> str:
        v = diag["variants"][key]
        return (
            f"| {label} | {mb(v['bytes'])} | {pct(v['accuracy'])} | not run | not run | not run |"
        )

    after_20 = box["memory_peak_after_20_predictions"]["program_mib"]
    readme = [
        f"**{lab}** accuracy on **lab photos**",
        f"On **{photos} real field\n> photos** it was right only **{wild}** of the time "
        f"({f['top1_hits']} of {photos})",
        f"one frozen test split of {n} images",
        f"| none | {pct(c0['accuracy'])} | {c0['macro_f1']:.4f} |",
        f"| {pct(c1['accuracy'])} | {c1['macro_f1']:.4f} |",
        f"| **{lab}** | **{c3['macro_f1']:.4f}** |",
        f"on {photos} field photos from {f['n_classes']} of the {eda['classes']} classes",
        f"| | Lab test split (n = {n}) | Field photos (n = {photos}) |",
        f"| Top-1 correct | {lab} | **{wild}** |",
        f"| Top-3 correct | not reported | {pct(f['top3_hit_rate'], 1)} |",
        f"| Crop correct | not reported | {pct(f['crop_hit_rate'], 1)} |",
        f"T = {c3['temperature_scaling']['temperature']:.3f}",
        f"(ECE) from {c3['calibration']['ece']:.4f} to\n"
        f"{c3['temperature_scaling']['calibration_after']['ece']:.4f}",
        f"mean confidence is still {f['mean_calibrated_confidence_wrong']:.2f}, "
        f"and {sure} of the {len(wrong)} wrong\nanswers had a confidence of 0.90 or more",
        f"PlantVillage<br/>{eda['classes']} classes",
        f"({int(grouped[1])} groups, {int(grouped[2]):,} images). {kept} images remain",
        f"to {cam['max_cam_diff']:.1e} on {cam['n_images']} validation images",
        f"{pct(ok['median_cam_on_leaf'], 0)} of it is on the leaf, which covers "
        f"{pct(ok['median_leaf_area'], 0)} of",
        row("PyTorch", "pytorch"),
        row("**ONNX fp32 (served)**", "fp32"),
        row("INT8 static, MinMax calibration", "int8_static"),
        row("INT8 dynamic, all layers", "int8_dynamic"),
        f"measured, {mb(cleaned['bytes_before'] - cleaned['bytes_after'])} MB of exporter debug "
        f"text was removed",
        diagnosis("INT8 static, Percentile calibration", "static_percentile"),
        diagnosis("INT8 dynamic, linear layer only", "dynamic_gemm_matmul_only"),
        f"is **{x1}** faster than PyTorch\nwith 1 thread and **{xn}** with default threads",
        f"the same class on all {n} test images",
        f"lose at most {100 * val['targets']['max_drop']:.0f} point of accuracy, shrink the file "
        f"at least {val['targets']['min_size_ratio']:.0f}x and run at least "
        f"{val['targets']['min_p95_speedup']:.1f}x",
        f"in {small['p95_ms']:.1f} ms at p95 and a 12-megapixel photo in {large['p95_ms']:.1f} ms",
        f"with 512 MB of memory and {limits['cpus']} CPU",
        f"| Image size, compressed | {box['image_mb']} MB |",
        f"| Start-up | {box['startup_s']:.1f} s |",
        f"| Peak memory after 20 predictions | {after_20} MiB |",
        f"256 x 256 photo | {box['plantvillage_256px']['p95_s']} s |",
        f"12-megapixel photo | {box['phone_like_12mp']['p95_s']} s |",
        f"{lab} drops to {wild} on field photos",
        f"one photo is {100 / photos:.1f} points",
        f"three of the {eda['classes']} classes",
        f"**{eda['classes']} classes, {eda['crops']} crops.**",
        f"(F1 {weakest[1]['f1']:.4f})",
        f"reaches {pct(background['accuracy'], 1)} accuracy, against "
        f"{pct(background['majority_class_rate'], 1)}",
    ]
    return readme


# Numbers that describe the setup, not a result.
NOT_MEASURED = [
    r"\]\([^)]*\)",  # link targets
    r"C3-224-FULL",
    r"https?://[^\s)>]+",
    r"(arXiv|doi):[\d./]+",
    r"\(20\d\d\)",
    r"CC0 1\.0|CC BY 4\.0|Apache-2\.0|ImageNet-1k",
    r"EfficientNet-B0|MobileNetV3|INT8|SHA-256|x86-64|fp32|F1",
    r"p95|\b1 thread\b|batch size 1\b|[Tt]op[- ][13]\b|\bC[013]\b",
    r"Ryzen 5 5625U|Python 3\.11",
    r"127\.0\.0\.1:\d+(:\d+)?",
    r"256 x 256|12-megapixel|7 x 7|10% subset",
    r"\b3 files\b",
    r"mohitsingh1804",
]
BANNED = [r"\bdeployed\b"]  # until the demo is online


def problems(text: str, expected: list[str], banned: list[str]) -> list[str]:
    found = [f"not in the text (or changed): {c!r}" for c in expected if c not in text]
    rest = text
    for claim in sorted(expected, key=len, reverse=True):
        rest = rest.replace(claim, " ")
    for pattern in NOT_MEASURED:
        rest = re.sub(pattern, " ", rest)
    rest = re.sub(r"^\s*\d+\. ", " ", rest, flags=re.M)  # numbered lists
    for line in rest.splitlines():
        found += [
            f"number without a source: {x!r} in {line.strip()!r}"
            for x in re.findall(r"\d[\d.,]*", line)
        ]
    found += [f"wording not allowed: {b!r}" for b in banned if re.search(b, text, re.I)]
    return found


def check() -> list[str]:
    text = (ROOT / "README.md").read_text()
    out = [f"README.md: {p}" for p in problems(text, claims(), BANNED)]
    for target in re.findall(r"\]\((?!https?:)([^)#]+)\)", text):
        if not (ROOT / target).exists():
            out.append(f"README.md: broken link {target}")
    return out


def main() -> None:
    found = check()
    if found:
        raise SystemExit("\n".join(found))
    print(f"ok: {len(claims())} README statements match reports/")


if __name__ == "__main__":
    main()
