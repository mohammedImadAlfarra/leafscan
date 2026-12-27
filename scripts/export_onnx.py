"""Export C3 to ONNX, check parity, quantize to INT8 (Phase 9).

Outputs: models/*.onnx (+ .sha256), reports/export.json.

Order is enforced: fp32 export -> parity on seeded validation images (QR-05-01) -> INT8. If parity
fails, nothing is quantized. ``--static`` adds static INT8 calibrated on seeded TRAIN images only.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import onnx
import onnxruntime as ort
import torch
import yaml

from leafscan.config import load_config
from leafscan.export import (
    export_onnx,
    onnx_session,
    parity,
    quantize_dynamic_int8,
    quantize_static_int8,
    seeded_images,
)
from leafscan.model import model_from_checkpoint, sha256_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--export-config", default="configs/export.yaml")
    parser.add_argument(
        "--static", action="store_true", help="also build static INT8 (train calib)"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    xcfg = yaml.safe_load(Path(args.export_config).read_text())
    reports, processed = cfg.paths.reports_dir, cfg.paths.processed_dir
    out = {k: Path(v) for k, v in xcfg["outputs"].items()}
    report_path = reports / "export.json"
    report: dict[str, Any] = json.loads(report_path.read_text()) if report_path.exists() else {}

    ckpt = Path(xcfg["checkpoint"])
    tested = json.loads((reports / "metrics.json").read_text())["C3"]
    if sha256_bytes(ckpt) != tested["checkpoint_sha256"]:
        raise RuntimeError("checkpoint differs from the one evaluated on test")
    model, meta = model_from_checkpoint(ckpt)  # checksum + weights_only (QR-07)
    size = meta["image_size"]

    if not args.static:
        export_onnx(model, out["fp32"], size, xcfg["opset"])
        paths, batch = seeded_images(processed / "val.csv", xcfg["parity_images"], cfg.seed, size)
        check = parity(model, onnx_session(out["fp32"]), batch)
        check["images"] = paths
        report["parity_fp32"] = check
        print(
            f"parity fp32: max |diff| {check['max_abs_diff']:.2e} (tol {check['tolerance']:.0e}), "
            f"same top-1 {check['same_top1']}/{check['n_images']}"
        )
        if not check["passed"]:
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            raise RuntimeError("QR-05-01 parity failed: no INT8 model is built")
        quantize_dynamic_int8(out["fp32"], out["int8_dynamic"])
        variants = ["fp32", "int8_dynamic"]
    else:
        if not report.get("parity_fp32", {}).get("passed"):
            raise RuntimeError("run `make export` first: fp32 parity must pass before INT8")
        _, calib = seeded_images(
            processed / "train.csv", xcfg["static_calibration_images"], cfg.seed, size
        )
        quantize_static_int8(out["fp32"], out["int8_static"], list(calib))
        report["static_calibration"] = {"source": "train", "n_images": len(calib), "seed": cfg.seed}
        variants = ["int8_static"]

    report["checkpoint"] = {"path": str(ckpt), "sha256": tested["checkpoint_sha256"]}
    report["opset"] = xcfg["opset"]
    report["versions"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
    }
    files = report.setdefault("files", {})
    for v in variants:
        p = out[v]
        files[v] = {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_bytes(p)}
        print(f"{v}: {p} {p.stat().st_size / 1e6:.2f} MB")
    report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
