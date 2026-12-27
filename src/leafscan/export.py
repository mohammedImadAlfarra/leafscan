"""ONNX export, parity and INT8 quantization of the C3 model (Phase 9, QR-05).

Flow: PyTorch (eval) -> ``export_onnx`` (fp32, input ``input`` (N, 3, H, W), output ``logits``,
dynamic batch) -> ``onnx.checker`` -> parity vs PyTorch (``max |diff| < 1e-4``, QR-05-01) -> INT8.
Every ``.onnx`` file gets a ``.sha256``; ``onnx_session`` refuses a file whose checksum differs.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from torch import nn

from leafscan.data import read_manifest
from leafscan.inference import preprocess
from leafscan.integrity import write_checksum
from leafscan.serving import FEATURES, INPUT, OUTPUT
from leafscan.serving import onnx_logits as onnx_logits
from leafscan.serving import onnx_session as onnx_session

PARITY_TOL = 1e-4  # QR-05-01
STACK_TRACE = "pkg.torch.onnx.stack_trace"  # exporter debug text with paths of this machine


def remove_stack_traces(model: onnx.ModelProto) -> int:
    """Drop the exporter's stack traces, which name local folders (DEC-020)."""
    removed = 0
    for node in model.graph.node:
        kept = [p for p in node.metadata_props if p.key != STACK_TRACE]
        removed += len(node.metadata_props) - len(kept)
        del node.metadata_props[:]
        node.metadata_props.extend(kept)
    return removed


def export_onnx(model: nn.Module, path: Path, image_size: int, opset: int) -> str:
    """Export ``model`` (eval mode) to fp32 ONNX with a dynamic batch axis; returns the SHA-256."""
    model.eval()
    dummy = torch.zeros(1, 3, image_size, image_size)
    batch = torch.export.Dim("batch", min=1, max=64)
    program = torch.onnx.export(
        model,
        (dummy,),
        dynamo=True,
        input_names=[INPUT],
        output_names=[OUTPUT],
        opset_version=opset,
        dynamic_shapes=({0: batch},),
        external_data=False,
    )
    if program is None:
        raise RuntimeError("torch.onnx.export returned no program")
    program.save(str(path))
    proto = onnx.load(str(path))
    remove_stack_traces(proto)
    onnx.save(proto, str(path))
    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    return write_checksum(path)


def pooled_feature_tensor(graph: onnx.GraphProto) -> str:
    """Name of the last feature map, only if the graph ends in: global average pooling over H and W
    -> flatten -> one linear layer -> ``logits``. Anything else is refused (the closed-form CAM in
    ``leafscan.serving`` would be wrong)."""
    producer = {out: n for n in graph.node for out in n.output}
    chain, name = [], OUTPUT
    for _ in range(3):
        node = producer[name]
        chain.append(node)
        name = node.input[0]
    ops = [n.op_type for n in chain]
    if ops != ["Gemm", "Reshape", "ReduceMean"]:
        raise ValueError(f"unexpected layers after the feature map: {ops[::-1]}")
    axes = {i.name: onnx.numpy_helper.to_array(i) for i in graph.initializer}[chain[2].input[1]]
    if sorted(int(a) % 4 for a in axes) != [2, 3]:
        raise ValueError(f"pooling is not over height and width: axes {axes.tolist()}")
    users = [n for n in graph.node if name in n.input]
    if len(users) != 1:
        raise ValueError("the feature map feeds more than the pooling layer")
    return name


def export_with_features(src: Path, dst: Path) -> np.ndarray:
    """Copy ``src`` (left untouched) to ``dst`` with the feature map as a second output.

    Returns the classifier weights (classes, K) read from the same file.
    """
    model = onnx.load(str(src))
    graph = model.graph
    name = pooled_feature_tensor(graph)
    gemm = next(n for n in graph.node if OUTPUT in n.output)
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in gemm.attribute}
    if attrs.get("transB", 0) != 1 or attrs.get("alpha", 1.0) != 1.0:
        raise ValueError(f"unexpected linear layer attributes: {attrs}")
    weights = next(i for i in graph.initializer if i.name == gemm.input[1])
    graph.node.append(onnx.helper.make_node("Identity", [name], [FEATURES], name="features_output"))
    graph.output.append(
        onnx.helper.make_tensor_value_info(
            FEATURES, onnx.TensorProto.FLOAT, ["batch", weights.dims[1], None, None]
        )
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(dst))
    write_checksum(dst)
    return np.array(onnx.numpy_helper.to_array(weights), dtype=np.float32)


def parity(model: nn.Module, session: ort.InferenceSession, batch: np.ndarray) -> dict[str, Any]:
    """QR-05-01: PyTorch vs ONNX logits on the same inputs, one image at a time."""
    model.eval()
    diffs, same_top1 = [], 0
    with torch.no_grad():
        for x in batch:
            ref = model(torch.from_numpy(x[None])).numpy()
            got = onnx_logits(session, x[None])
            diffs.append(float(np.abs(ref - got).max()))
            same_top1 += int(ref.argmax() == got.argmax())
    max_diff = max(diffs)
    return {
        "n_images": len(batch),
        "max_abs_diff": max_diff,
        "tolerance": PARITY_TOL,
        "passed": max_diff < PARITY_TOL,
        "same_top1": same_top1,
    }


def preprocessed_for_quant(src: Path, dst: Path) -> Path:
    """ONNX Runtime's recommended pre-processing (shape inference, graph optimization) for INT8."""
    quant_pre_process(str(src), str(dst), skip_symbolic_shape=True)
    return dst


def quantize_dynamic_int8(src: Path, dst: Path) -> str:
    """Dynamic INT8: int8 weights; activation scales computed per inference (no calibration)."""
    prep = preprocessed_for_quant(src, dst.with_suffix(".prep.onnx"))
    quantize_dynamic(str(prep), str(dst), weight_type=QuantType.QInt8)
    prep.unlink()
    return write_checksum(dst)


class ArrayReader(CalibrationDataReader):  # type: ignore[misc]
    """Feeds preprocessed calibration images (TRAIN only) one at a time to ``quantize_static``."""

    def __init__(self, batches: Sequence[np.ndarray]) -> None:
        self._items: Iterator[np.ndarray] = iter(batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        x = next(self._items, None)
        return None if x is None else {INPUT: x[None].astype(np.float32)}


def quantize_static_int8(src: Path, dst: Path, calibration: Sequence[np.ndarray]) -> str:
    """Static INT8 (QDQ): activation ranges fixed from calibration images; per-channel weights."""
    prep = preprocessed_for_quant(src, dst.with_suffix(".prep.onnx"))
    quantize_static(
        str(prep),
        str(dst),
        ArrayReader(calibration),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    prep.unlink()
    return write_checksum(dst)


def seeded_images(manifest: Path, n: int, seed: int, size: int) -> tuple[list[str], np.ndarray]:
    """``n`` seeded rows of a split manifest through the shared ``preprocess`` (QR-04)."""
    rows = random.Random(seed).sample(read_manifest(manifest), n)
    arrays = []
    for r in rows:
        with Image.open(r["path"]) as img:
            arrays.append(preprocess(img, size))
    return [r["path"] for r in rows], np.stack(arrays)


def batched_logits(
    predictors: dict[str, Callable[[np.ndarray], np.ndarray]],
    paths: Sequence[str],
    size: int,
    batch: int,
) -> dict[str, np.ndarray]:
    """Logits of every predictor on the same images, preprocessed once per batch (QR-04)."""
    out: dict[str, list[np.ndarray]] = {name: [] for name in predictors}
    for start in range(0, len(paths), batch):
        arrays = []
        for p in paths[start : start + batch]:
            with Image.open(p) as img:
                arrays.append(preprocess(img, size))
        x = np.stack(arrays)
        for name, predict in predictors.items():
            out[name].append(predict(x))
    return {name: np.concatenate(chunks) for name, chunks in out.items()}


def meets_targets(
    candidate: dict[str, Any], baseline: dict[str, Any], targets: dict[str, float]
) -> dict[str, bool]:
    """Targets for an INT8 candidate vs a baseline; every check must pass to serve INT8.

    ``candidate``/``baseline``: ``accuracy``, ``macro_f1`` (validation), ``bytes`` and
    ``p95_ms`` per thread setting. Accuracy and macro-F1 may each drop at most ``max_drop``.
    """
    checks = {
        "accuracy_within_1_point": baseline["accuracy"] - candidate["accuracy"]
        <= targets["max_drop"],
        "macro_f1_within_1_point": baseline["macro_f1"] - candidate["macro_f1"]
        <= targets["max_drop"],
        "size_ratio": baseline["bytes"] / candidate["bytes"] >= targets["min_size_ratio"],
    }
    for setting, p95 in baseline["p95_ms"].items():
        checks[f"p95_speedup_{setting}"] = (
            p95 / candidate["p95_ms"][setting] >= targets["min_p95_speedup"]
        )
    checks["all"] = all(checks.values())
    return checks


def check_test_eval_allowed(
    out_json: Path, selection_json: Path, test_manifest_sha: str, frozen_sha: str
) -> None:
    """Guards of the one-time test pass of the exported models (QR-03, DEC-016), in this order."""
    if test_manifest_sha != frozen_sha:
        raise RuntimeError("test manifest hash differs from the frozen hash: refusing to evaluate")
    if not selection_json.exists():
        raise RuntimeError("choose the served model on validation first (`make export-val`)")
    if out_json.exists():
        raise RuntimeError(f"{out_json} exists: exported models are evaluated on test once")


def drop_vs_reference(variant: dict[str, Any], reference: dict[str, Any]) -> dict[str, float]:
    """QR-05-02: accuracy and macro-F1 drop of an exported model vs PyTorch C3 on the same
    test split (positive = worse); points = drop x 100."""
    acc = reference["accuracy"] - variant["accuracy"]
    f1 = reference["macro_f1"] - variant["macro_f1"]
    return {
        "accuracy_drop": acc,
        "macro_f1_drop": f1,
        "accuracy_drop_points": 100 * acc,
        "macro_f1_drop_points": 100 * f1,
    }
