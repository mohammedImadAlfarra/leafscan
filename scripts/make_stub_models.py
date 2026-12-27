"""Tiny stand-in serving files, so CI can build and run the image without the real model (DEC-018).

Writes ``configs/serving.json`` and ``models/`` under ``--out``: same names, inputs, outputs and
classes as the real files, but random weights. Predictions are meaningless on purpose, and the
version says "stub". Refuses to write into this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = 8


def build(path: Path, weights: np.ndarray, with_features: bool) -> None:
    rng = np.random.default_rng(0)
    size = 224
    kernel = rng.normal(size=(CHANNELS, 3, 32, 32)).astype(np.float32) / 32
    outputs = [("logits", ["n", weights.shape[0]])]
    if with_features:
        outputs.append(("features", ["n", CHANNELS, 7, 7]))
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["input", "kernel"], ["conv"], strides=[32, 32]),
            helper.make_node("Relu", ["conv"], ["features"]),
            helper.make_node("GlobalAveragePool", ["features"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["flat"]),
            helper.make_node("Gemm", ["flat", "weights"], ["logits"], transB=1),
        ],
        "stub",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["n", 3, size, size])],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n, shape in outputs],
        [numpy_helper.from_array(kernel, "kernel"), numpy_helper.from_array(weights, "weights")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def write_stub(out: Path) -> None:
    if out.resolve() == ROOT:
        raise SystemExit("refusing to overwrite the real model files: choose another --out")
    manifest = json.loads((ROOT / "configs/serving.json").read_text())
    weights = np.random.default_rng(1).normal(size=(len(manifest["classes"]), CHANNELS))
    weights = weights.astype(np.float32)
    paths = {name: out / entry["path"] for name, entry in manifest["files"].items()}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    build(paths["predict"], weights, with_features=False)
    build(paths["explain"], weights, with_features=True)
    np.save(paths["cam_weights"], weights, allow_pickle=False)
    manifest["model_version"] = "stub-random-weights"
    for name, path in paths.items():
        data = path.read_bytes()
        manifest["files"][name].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    (out / "configs").mkdir(exist_ok=True)
    (out / "configs/serving.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    write_stub(parser.parse_args().out)


if __name__ == "__main__":
    main()
