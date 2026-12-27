"""Files the demo and the API load (Phase 10, DEC-017).

Writes models/C3-224-FULL-explain.onnx, models/C3-224-FULL-cam-weights.npy,
reports/cam_parity.json and, only if every check passes, configs/serving.json.

The approved fp32 ONNX file is read, never written. The torch-free heat map is accepted only if, on
seeded VALIDATION images, its file gives the approved logits (< 1e-4) and the normalized map equals
the Phase 8 Grad-CAM before resizing (< 1e-3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from leafscan.config import load_config
from leafscan.explain import grad_cam_lowres, target_layer
from leafscan.export import export_with_features, seeded_images
from leafscan.integrity import sha256_bytes
from leafscan.model import model_from_checkpoint
from leafscan.serving import FEATURES, INPUT, OUTPUT, class_activation_map, onnx_session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--app-config", default="configs/app.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    app = yaml.safe_load(Path(args.app_config).read_text())
    out = {k: Path(v) for k, v in app["build"]["files"].items()}
    tol = app["build"]["tolerance"]
    reports = cfg.paths.reports_dir
    tested = json.loads((reports / "metrics.json").read_text())["C3"]
    approved = json.loads((reports / "export.json").read_text())["files"]["fp32"]["sha256"]
    checkpoint = Path(tested["checkpoint"])
    if sha256_bytes(checkpoint) != tested["checkpoint_sha256"]:
        raise RuntimeError("checkpoint differs from the one evaluated on test")
    if sha256_bytes(out["predict"]) != approved:
        raise RuntimeError("the fp32 ONNX file is not the approved one (reports/export.json)")

    weights = export_with_features(out["predict"], out["explain"])
    np.save(out["cam_weights"], weights, allow_pickle=False)

    model, meta = model_from_checkpoint(checkpoint)
    layer = target_layer(
        model, yaml.safe_load(Path("configs/explain.yaml").read_text())["target_layer"]
    )
    predict, explain = onnx_session(out["predict"]), onnx_session(out["explain"])
    paths, batch = seeded_images(
        cfg.paths.processed_dir / "val.csv",
        app["build"]["images"],
        cfg.seed + 2,
        meta["image_size"],
    )
    rows = []
    for path, x in zip(paths, batch[:, None], strict=True):
        ref_logits = predict.run([OUTPUT], {INPUT: x})[0]
        logits, features = explain.run([OUTPUT, FEATURES], {INPUT: x})
        c = int(ref_logits.argmax())
        ref_cam = grad_cam_lowres(model, layer, torch.from_numpy(x), c)
        cam = class_activation_map(features[0], weights[c])
        rows.append(
            {
                "image": path,
                "predicted": meta["classes"][c],
                "max_logit_diff": float(np.abs(logits - ref_logits).max()),
                "max_cam_diff": float(np.abs(cam - ref_cam).max()),
                "cam_shape": list(cam.shape),
                "cam_max": float(ref_cam.max()),
            }
        )
    worst = {k: max(r[k] for r in rows) for k in ("max_logit_diff", "max_cam_diff")}
    passed = worst["max_logit_diff"] < tol["logits"] and worst["max_cam_diff"] < tol["cam"]
    report = {
        "split": "validation",
        "n_images": len(rows),
        "n_predicted_classes": len({r["predicted"] for r in rows}),
        "tolerance": tol,
        **worst,
        "passed": passed,
        "images": rows,
    }
    (reports / "cam_parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{len(rows)} validation images: max |logit diff| {worst['max_logit_diff']:.2e}, "
        f"max |CAM diff| {worst['max_cam_diff']:.2e} -> {'passed' if passed else 'FAILED'}"
    )
    if not passed:
        raise RuntimeError("torch-free CAM does not match Grad-CAM: serving manifest not written")

    field = json.loads((reports / "field_check.json").read_text())["summary"]
    manifest = {
        "model_version": f"C3-224-FULL-{approved[:12]}",
        "image_size": meta["image_size"],
        "temperature": tested["temperature_scaling"]["temperature"],
        "field_check": {
            "n_photos": field["n_photos"],
            "top1_hit_rate": field["top1_hit_rate"],
        },
        "files": {
            k: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_bytes(p)}
            for k, p in out.items()
        },
        "classes": meta["classes"],
    }
    Path(app["manifest"]).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"-> {app['manifest']}")


if __name__ == "__main__":
    main()
