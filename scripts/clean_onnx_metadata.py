"""One-time clean-up of the two served ONNX files (DEC-020) -> reports/onnx_metadata.json.

The exporter had written stack traces with local folder names into both files. This removes only
that text, keeps the originals in models/original/, and stops before replacing anything unless every
weight is byte-identical and the outputs are bit-identical on seeded VALIDATION images. New exports
are clean from the start (``leafscan.export.export_onnx``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx

from leafscan.config import load_config
from leafscan.export import STACK_TRACE, remove_stack_traces, seeded_images
from leafscan.integrity import sha256_bytes, write_checksum
from leafscan.serving import INPUT, onnx_session

N_IMAGES = 500
BACKUP = Path("models/original")


def weights(model: onnx.ModelProto) -> dict[str, tuple[int, tuple[int, ...], bytes]]:
    return {
        t.name: (t.data_type, tuple(t.dims), onnx.numpy_helper.to_array(t).tobytes())
        for t in model.graph.initializer
    }


def outputs(path: Path, batch: np.ndarray) -> list[list[np.ndarray]]:
    session = onnx_session(path)  # verifies the SHA-256 file first (QR-07)
    return [session.run(None, {INPUT: x[None]}) for x in batch]


def main() -> None:
    cfg = load_config("configs/train.yaml")
    manifest_path = Path("configs/serving.json")
    manifest = json.loads(manifest_path.read_text())
    size = manifest["image_size"]
    _, batch = seeded_images(cfg.paths.processed_dir / "val.csv", N_IMAGES, cfg.seed + 3, size)
    report: dict[str, Any] = {
        "removed": STACK_TRACE,
        "split": "validation",
        "n_images": N_IMAGES,
        "files": {},
    }
    BACKUP.mkdir(exist_ok=True)
    staged = []
    for key in ("predict", "explain"):
        entry = manifest["files"][key]
        path = Path(entry["path"])
        if sha256_bytes(path) != entry["sha256"]:
            raise RuntimeError(f"{path} is not the file pinned in {manifest_path}")
        backup, new = BACKUP / path.name, path.with_suffix(".clean.onnx")
        if backup.exists():
            raise RuntimeError(f"{backup} exists: this clean-up was already done")
        before, after = onnx.load(str(path)), onnx.load(str(path))
        removed = remove_stack_traces(after)
        if not removed:
            raise RuntimeError(f"{path} is already clean")
        onnx.checker.check_model(after, full_check=True)
        onnx.save(after, str(new))
        write_checksum(new)

        after = onnx.load(str(new))  # compare what is on disk
        old_w, new_w = weights(before), weights(after)
        a, b = outputs(path, batch), outputs(new, batch)
        remove_stack_traces(before)
        checks = {
            "weights_byte_identical": old_w == new_w,
            "rest_of_file_identical": before == after,
            "outputs_bit_identical": all(
                x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
                for r, s in zip(a, b, strict=True)
                for x, y in zip(r, s, strict=True)
            ),
            "no_local_path": str(Path.home()).encode() not in new.read_bytes(),
        }
        report["files"][key] = {
            "path": str(path),
            "stack_traces_removed": removed,
            "bytes_before": entry["bytes"],
            "bytes_after": new.stat().st_size,
            "sha256_before": entry["sha256"],
            "sha256_after": sha256_bytes(new),
            "n_weight_tensors": len(new_w),
            "weights_sha256": hashlib.sha256(
                b"".join(new_w[k][2] for k in sorted(new_w))
            ).hexdigest(),
            "outputs_per_image": len(b[0]),
            "max_abs_diff": max(
                float(np.abs(x - y).max())
                for r, s in zip(a, b, strict=True)
                for x, y in zip(r, s, strict=True)
            ),
            **checks,
        }
        print(key, json.dumps(report["files"][key], indent=2))
        if not all(checks.values()):
            raise RuntimeError(f"{path}: not identical, nothing was replaced")
        staged.append((path, new, backup, entry))

    for path, new, backup, entry in staged:
        shutil.copy2(path, backup)
        write_checksum(backup)
        if sha256_bytes(backup) != entry["sha256"]:
            raise RuntimeError(f"backup of {path} is damaged")
        new.replace(path)
        new.with_suffix(".onnx.sha256").unlink()
        entry["sha256"], entry["bytes"] = write_checksum(path), path.stat().st_size
    manifest["model_version"] = f"C3-224-FULL-{manifest['files']['predict']['sha256'][:12]}"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    export_path = cfg.paths.reports_dir / "export.json"
    export = json.loads(export_path.read_text())
    export["files"]["fp32"] = {**manifest["files"]["predict"]}
    export_path.write_text(json.dumps(export, indent=2) + "\n")
    (cfg.paths.reports_dir / "onnx_metadata.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
