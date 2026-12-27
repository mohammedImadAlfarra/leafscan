# 7. Optimization: ONNX export, INT8 and CPU latency

Full generated tables: `reports/optimization.md`. Decision record: DEC-016. LeafScan serves the **fp32 ONNX** model.

## 7.1 Export and parity

The C3 checkpoint is exported in eval mode to ONNX (opset 18, input `input`, output `logits`, dynamic batch axis) and
checked with `onnx.checker`. Nothing is quantized unless the fp32 file first matches PyTorch: on 10 seeded validation
images the largest logit difference is 1.86e-05 (tolerance 1e-4) with the same top-1 on 10/10 (QR-05-01). Every model
file has a SHA-256 that is verified before loading.

## 7.2 INT8: measured and rejected

INT8 would be served only if it met every target against ONNX fp32: accuracy and macro-F1 within 1 point, at least 3x
smaller, and p95 at least 1.5x faster with 1 thread and with default threads. Selection used validation only.

| Model | Val. accuracy | Val. macro-F1 | Size (MB) |
|---|---|---|---|
| PyTorch C3 | 0.9977 | 0.9966 | 16.52 |
| **ONNX fp32 (served)** | 0.9977 | 0.9966 | 16.47 |
| INT8 static, Percentile calibration | 0.9387 | 0.9327 | 5.24 |
| INT8 static, MinMax calibration | 0.7002 | 0.6487 | 5.24 |
| INT8 dynamic, Gemm/MatMul only | 0.9977 | 0.9966 | 16.57 |
| INT8 dynamic, all layers | 0.0278 | 0.0123 | 4.61 |

The loss comes from quantizing the convolutions: with Conv left in fp32 the accuracy is intact, but the network is
almost only Conv (81 Conv nodes, 1 Gemm), so the file no longer shrinks. Which Conv layers cause it was not isolated.
The trade-off accepted is a 16.47 MB file instead of 5.24 MB, for no loss of accuracy.

The size of the served file is after 0.25 MB of exporter debug text, which named local folders, was removed (DEC-020). It was
16.72 MB when it was measured. All 167 weight tensors are byte-identical and the outputs are bit-identical on 500 validation
images (`reports/onnx_metadata.json`), so every result in this section still holds. The INT8 files were not cleaned.

## 7.3 One-time test pass (QR-05-02)

Run once, after the decision was committed; it selected nothing.

| Model | Test accuracy | Test macro-F1 | Drop vs PyTorch (points) |
|---|---|---|---|
| **ONNX fp32 (served)** | 0.9966 | 0.9944 | 0.00 / 0.00 |
| INT8 static, MinMax | 0.6916 | 0.6407 | 30.50 / 35.37 |
| INT8 dynamic, all layers | 0.0272 | 0.0092 | 96.93 / 98.52 |

ONNX fp32 predicts the same class as PyTorch on all 8,151 test images. The two diagnosis variants (Percentile,
Gemm/MatMul only) were never run on the test split.

## 7.4 CPU latency (QR-10)

AMD Ryzen 5 5625U (6 cores / 12 threads), AC power, `powersave` governor; batch 1, model call only (no image decoding or
preprocessing); 20 warm-up and 200 timed runs per round, 7 interleaved rounds. Median over rounds, p95 range in brackets.

| Model | p50 / p95 ms, 1 thread | p50 / p95 ms, default threads |
|---|---|---|
| PyTorch C3 | 22.70 / 23.54 (23.04-24.19) | 13.98 / 14.80 (14.10-14.99) |
| **ONNX fp32 (served)** | 11.79 / 12.22 (12.17-13.89) | 6.58 / 7.05 (7.00-7.27) |
| INT8 static, MinMax | 10.91 / 11.25 (11.18-11.64) | 8.38 / 8.78 (8.68-9.22) |
| INT8 dynamic, all layers | 76.45 / 78.42 (78.00-80.58) | 130.61 / 135.38 (133.05-137.56) |

**ONNX fp32 is 1.93x faster than PyTorch at p95 with 1 thread and 2.10x with default threads.** The run was stable:
the slowest round's p95 was at most 1.14x the fastest (limit for "unstable": 1.25x). Static INT8 is only 1.09x faster
than ONNX fp32 with 1 thread and slower with default threads; dynamic INT8 is 6.4x and 19x slower. The Percentile variant
was not in this run: it has the same graph as MinMax with different scales.
