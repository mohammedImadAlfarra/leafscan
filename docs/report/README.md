# LeafScan: final report

## Summary

LeafScan names the crop and disease on a leaf photo (38 PlantVillage classes), gives a calibrated confidence, shows a heat map
of where the model looked, and runs on a CPU without PyTorch.

- **On lab photos it is very accurate.** The fine-tuned EfficientNet-B0 (C3) reaches 99.66 % accuracy and 0.9944 macro-F1 on a
  frozen test split of 8,151 images that shares no known duplicate photo with training.
- **On field photos it is not.** The same model is right on 22.5 % of 40 field photos (9 of 40), and its mean confidence on the
  wrong ones is still 0.69. It must not be used for diagnosis.
- **ONNX helps, INT8 does not.** The fp32 ONNX file gives the same class as PyTorch on every test image and is 1.93x (1 thread)
  and 2.10x (default threads) faster at p95. INT8 was rejected: no version kept the accuracy, shrank the file and ran faster.
- **It fits a small server.** Locally, with 512 MB of memory and 0.1 CPU, the container peaked at 305 MiB over 20
  predictions. The demo is now [online](https://leafscan-wwth.onrender.com).
- **There is no "not a leaf" answer.** Any picture gets three of the 38 classes.

## Sections

1. [Problem and impact](01_problem.md)
2. [Data and quality](02_data_and_quality.md)
3. [Split and leakage](03_split_and_leakage.md)
4. [Models and training](04_models_and_training.md)
5. [Evaluation and calibration](05_evaluation_and_calibration.md)
6. [Explainability](06_explainability.md)
7. [Optimization](07_optimization.md)
8. [Deployment](08_deployment.md)
9. [Limitations](09_limitations.md)
10. [Lessons](10_lessons.md)

## Goals and results

| Goal, set before the work | Result | Met |
|---|---|---|
| C3 test macro-F1 of at least 0.95 | 0.9944 | yes |
| INT8 within 1 point of accuracy, at least 3x smaller, at least 1.5x faster | no version met all three | **no** |
| API p95 of at most 300 ms per image | 16.5 ms (256 px), 150.3 ms (12 megapixels) | yes |
| Calibration error before and after temperature scaling | 0.0023 before, 0.0015 after | reported |
| Field check with a clear statement of the limits | 22.5 % top-1 on 40 photos | reported |
| Public demo | [online](https://leafscan-wwth.onrender.com) on Render's free plan | yes |

## Quality rules

The code, the tests (`test_qrXX_NN_*`) and the [decision records](../DECISIONS.md) refer to these rules by number. "Phase N" in
comments and commands is the work step in which a part was made, from 0 (skeleton) to 12 (report).

| Rule | Meaning |
|---|---|
| QR-01 | Reproducibility: fixed seeds, pinned packages, saved configuration |
| QR-02 | No leakage: a duplicate group stays in one split; augmentation on train only |
| QR-03 | Frozen test set: used only for the final evaluation |
| QR-04 | One preprocessing function for evaluation, demo and API |
| QR-05 | Export correctness: ONNX must match PyTorch within a tolerance |
| QR-06 | Upload safety: size, type and pixel limits, safe decoding |
| QR-07 | Model loading safety: checksums, `weights_only=True` |
| QR-08 | Honest metrics: every README number comes from `reports/` |
| QR-09 | No secrets in the repository or in notebook outputs |
| QR-10 | Proper latency: warm-up, many runs, p50 and p95, two thread settings |

## Names

C0, C1 and C3 are the names of the trained conditions: always the largest class, a frozen MobileNetV3-Small on a 10 % subset,
and the fine-tuned EfficientNet-B0. C2 (EfficientNet-B0 with a frozen backbone) was optional and was not trained.
