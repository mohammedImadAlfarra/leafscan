# Decisions

Why things are the way they are. The numbers have gaps: records about the working process are not part of this repository.

## DEC-001 — Environment manager: uv
- Context: Phase 0 needs a Python 3.11 virtual environment; system `python3` is 3.14.
- Option A: `uv venv` + `uv pip`. Option B: `python3.11 -m venv` + `pip`.
- Trade-offs: uv is faster and pins the interpreter version; pip is more familiar. Both read the same `requirements*.txt`.
- Decision: A, 2026-12-12. Tooling only; CI and Docker still install with `pip` from the same files.

## DEC-002 — Dependency files: `requirements.txt` + `requirements-dev.txt`
- Context: pinned dependencies (QR-01); Docker must install runtime deps only.
- Option A: two pinned requirements files. Option B: extras in `pyproject.toml`.
- Trade-offs: A keeps the Docker image lean; B keeps one file.
- Decision: A, 2026-12-12. `requirements-dev.txt` holds development tools only.

## DEC-004 — gitleaks in CI from Phase 0
- Context: the plan added gitleaks only in Phase 11, but a Kaggle token is needed from Phase 1.
- Option A: add the gitleaks job in Phase 0. Option B: wait for Phase 11.
- Decision: A, 2026-12-12 (free, earlier protection for QR-09).

## DEC-006 — D-01 download source: Kaggle mirror `mohitsingh1804/plantvillage`
- Context: D-01 (Kaggle vs TFDS); Kaggle, with a download of about 1 GB at most. Login with the kaggle CLI
  2.2.5 and its own token file.
- Option A: `abdallahalidev/plantvillage-dataset` (4.37 GB: color + grayscale + segmented). Option B:
  `mohitsingh1804/plantvillage` (857 MB, color only, pre-split train/val).
- Trade-offs: A is the most cited mirror but 5× that limit; B has identical files (same names and byte sizes
  in a spot check) and fits the limit. Its train/val split is discarded; we re-split leakage-safe in Phase 3.
- Result: 38 classes, 54,305 images (the often quoted count is 54,303). The Mendeley page license is CC0 1.0.
- Also: `kaggle` + `six` (undeclared kaggle import) added to dev deps; `Pillow` added to runtime deps.
- Date: 2026-12-12.

## DEC-007 — Duplicate detection settings and exclusion policy
- Context: the plan asked for file-hash + pHash duplicate groups but set no hash size or threshold.
- Evidence (full all-pairs search + visual inspection, `reports/data_quality.md`): a 64-bit pHash linked different
  leaves (Raspberry vs Soybean) at distance 2. With a 256-bit pHash, same-label pairs up to 48 were nearly all the same
  leaf; all inspected cross-label pairs (from 38) were different leaves; from 52, chaining builds groups of 30–330.
- Decision: `phash_size: 16` (256 bits), link pairs with distance ≤ 48 **within the same label only**; exact copies
  (SHA-256) are linked regardless. Exclusions (recorded, raw files kept): corrupt files, extra exact copies (keep first
  path), identical bytes under two labels (all copies), and a manual list with reasons (1 file: mislabelled RGBA
  screenshot of a diseased pepper fruit in `Pepper,_bell___healthy`).
- Result: 54,305 scanned → 54,283 kept; 498 groups (1,112 images), largest 7.
- Also: new module `src/leafscan/quality.py` (keeps `data.py` focused); `data/processed/image_index.csv` is
  regenerable (`make quality`) and git-ignored.
- Date: 2026-12-12.

## DEC-008 — Notebooks committed without outputs
- Context: QR-09 forbids secrets in saved notebook outputs; automatic stripping was considered.
- Decision: no new tool. Notebooks write their figures/numbers to `reports/`; `make eda` executes headless without
  saving outputs; `make clean-notebooks` strips them; test `test_qr09_02_notebook_has_no_outputs` fails CI if a
  notebook with outputs is committed.
- Date: 2026-12-12.

## DEC-009 — Split ratios, committed manifests, frozen test hash file
- Ratios 70/15/15 (train/val/test), seed 42 from `configs/train.yaml`.
- Algorithm: per class, seeded shuffle of duplicate groups, then largest group first into the split with the largest
  *relative* deficit. A first version used the absolute deficit and silently sent all 498 multi-image groups to train
  (val/test had none); fixed before freezing, and test `test_duplicate_groups_reach_every_split` guards it.
- Result: 37,977 / 8,155 / 8,151 images; multi-image groups 1.94 % / 2.10 % / 2.00 % of each split.
- Manifests: `data/processed/{train,val,test}.csv` + `split_manifest.json` are committed (~10 MB) so Colab and CI use the
  identical split; `image_index.csv` (15 MB) stays git-ignored and regenerable.
- The frozen test hash lives in `tests/data/frozen_test_manifest.sha256`; `make splits` refuses to write a
  different test split; `QR-03-01` compares the committed `test.csv` to it.
- Date: 2026-12-12.

## DEC-010 — Phase 4 pipeline: shared preprocessing now, provisional resolution, augmentation
- `src/leafscan/inference.py::preprocess` (RGB → bilinear resize → /255 → ImageNet normalize → `(3, H, W)`)
  is created in Phase 4; the val/test transform (`EvalTransform`) is exactly this function, and the apps will call
  it in Phase 10 (QR-04; `QR-04-01` already checks the evaluation path).
- D-02 (224 / 192 / 160): real accuracy-vs-CPU-speed trade-off, so not decided here. `input.image_size: 224` is
  provisional (the size the pretrained backbones were trained at); Phase 5 measures SUBSET val macro-F1 and CPU
  latency at all three sizes and decides (see DEC-011).
- Augmentation (train only): RandomResizedCrop(0.7–1.0), flips, rotate ±30° with edge replication (reflection
  created mirrored leaf fragments in the corners, seen in the figure), ColorJitter (brightness/contrast/saturation
  0.3, hue 0.05 — small, disease colour is signal), light blur. Colour jitter also targets the background-colour
  shortcut found in the EDA.
- `albumentations==2.0.8` pinned: last MIT-licensed release (successor AlbumentationsX is AGPL).
- Per-worker seeding: albumentations 2.x has its own RNG, so `_seed_worker` reseeds it from `torch.initial_seed()`.
- Date: 2026-12-12.

## DEC-011 — Phase 5: C0/C1 baselines, D-02 = 224 px, training infrastructure
- C0 (majority = `Orange___Haunglongbing_(Citrus_greening)`): val accuracy 0.1013, val macro-F1 0.0048.
- C1 (MobileNetV3-Small, frozen backbone, 38,950 / 1,556,806 trainable params, SUBSET 10 %: 3,801 train / 819 val,
  CPU): best val macro-F1 0.9275 (accuracy 0.9438) at epoch 13 of 15, 246 s.
- D-02 evidence (`reports/resolution_sweep.md`): C1 val macro-F1 0.8828 / 0.9131 / 0.9275 at 160 / 192 / 224;
  EfficientNet-B0 PyTorch CPU p50 12.5 / 15.9 / 18.6 ms (default threads), 18.4 / 28.1 / 36.5 ms (1 thread).
  The API budget is p95 ≤ 300 ms, so the latency cost of 224 is small and its accuracy gain is the largest.
  **Decision: 224.**
- Infrastructure: MLflow with a local SQLite store (`mlruns/mlflow.db`, artifacts in `mlruns/artifacts/`); one
  experiment per condition; config, per-epoch metrics, checkpoint SHA-256, curves and per-class metrics logged.
  Validation summaries in `reports/val_runs/` (validation only, never test).
- Prepared for Phase 6 (no decision taken): stage-wise unfreezing (`trainable_blocks`, `head_warmup_epochs`,
  `backbone_lr_mult` with two AdamW parameter groups), a checksum-verified `<run>-last.pt` state every epoch,
  `--resume` (same MLflow run) and `--stop-after`. C3 keeps `trainable_blocks: null` until D-03 is decided.
- Date: 2026-12-12.

## DEC-012 — D-03: C3 unfreezing strategy and epochs (Phase 6)
- Context: C3 fine-tunes EfficientNet-B0 on the FULL split on a free Colab T4. The head starts random, so its first
  gradients are large and noisy; sending them straight into pretrained backbone weights can damage the features.
- Option A: 2 head-only epochs, then unfreeze the whole backbone with backbone LR = 0.1 x head LR, ~12 epochs.
- Option B: unfreeze only the last N stages. Faster, less overfitting risk, but N must be chosen and the ceiling is
  usually lower. Option C: gradual multi-stage unfreezing. Possibly best, but more complex and more GPU time.
- Decision (2026-12-13): **A**. `C3: trainable_blocks: -1, head_warmup_epochs: 2, backbone_lr_mult: 0.1,
  epochs: 12`; early stopping (patience 4) and the best checkpoint by val macro-F1 are unchanged.
- Code: a condition may set its own `epochs` (CLI `--epochs` > condition > `train.epochs`). Tests:
  `test_c3_config_matches_d03`, `test_condition_epochs_override_and_full_unfreeze`.

## DEC-013 — D-04: field-check photos from PlantDoc, local only (Phase 7)
- Decision (2026-12-13): PlantDoc (`pratikkayal/PlantDoc-Dataset`, CC BY 4.0, verified via the GitHub API,
  `LICENSE.txt` and README), 20–40 photos from classes that map to our 38, only the selected files downloaded.
- Finding: the README describes the images as internet-scraped; a visual check found 19 of the 40 selected photos
  with a visible third-party mark (Alamy, Shutterstock, Dreamstime, Colourbox, photographer credits). Options:
  A keep and state rights honestly, B exclude marked photos, C another source. **Chosen: A.**
- Applied: per-photo license note "Distributed in PlantDoc under CC BY 4.0; original rights of this photo
  unverified (internet-scraped)" and a visible-mark column; images git-ignored; only aggregate numbers published,
  never a field photo in the README, report or any figure (`test_no_field_photo_in_published_files`).
- Selection: pinned commit `5467f60`, `test/` folder, seeded round-robin over 26 mapped classes, max 2 per class,
  40 photos; each download must match the commit's Git blob id and decode safely. Excluded class: "Bell_pepper
  leaf spot" (generic, true class unknown). Excluded file: one Tomato Early blight slide collage with text (not a
  leaf photo), replaced by the next seeded pick of that class. Assumed mappings flagged in `configs/field.yaml` (own file: MLflow param keys cannot hold file paths, and the
  training config hash must not depend on the photo list).
- Consequence: field-photo Grad-CAM overlays are not published; field attention may only be described in text.

## DEC-014 — Phase 7 evaluation protocol: one-time test pass, ECE bins, temperature on validation (Phase 7)
- Context: the plan fixed the metric set and said the test split is evaluated once per condition, but left
  the evaluation settings open: ECE bin count, which conditions get temperature scaling, how "once" is enforced,
  and how the field check is scored.
- Decision:
  - Settings live in `configs/eval.yaml`, separate from `configs/train.yaml`, so the training config hash
    (traceability of C1/C3 runs) does not change. Conditions evaluated: C0, C1, C3. C2 (optional) has no
    checkpoint and is not evaluated; it stays optional.
  - Once only (QR-03): `scripts/evaluate_test.py` verifies the frozen test-manifest hash first, then refuses any
    condition already present in `reports/metrics.json`; `scripts/field_check.py` refuses if
    `reports/field_check.json` exists and if the checkpoint SHA-256 differs from the one evaluated on test. Run on
    2026-12-13 (test, 590 s CPU) and 2026-12-23 (field, 40 photos). Figures (`scripts/eval_figures.py`) only read saved results.
  - ECE: 15 equal-width confidence bins (common default; enough bins to show shape, few enough that the populated
    bins are not empty noise). Alternative rejected: 10 bins (coarser), adaptive (equal-mass) bins (harder to read).
  - Temperature scaling for C3 only: one scalar T fitted by minimizing NLL on the 8,155 validation
    logits (bounded search over log T in [-3, 3]); never fitted on test or field photos. Result T = 1.220.
    C1 is left uncalibrated (SUBSET baseline, not served).
  - Error examples: misclassified test images of the top 4 confused pairs, up to 4 per pair, sampled with
    `seed` (never hand-picked). Field photos are never drawn (DEC-013).
  - Field check scoring: top-1, top-3 and crop-correct (top-1 crop equals the true crop) hit rates, plus mean
    calibrated confidence on right vs wrong photos; the shared `inference.preprocess` is used unchanged (QR-04),
    even though it stretches non-square photos (known issue, not tuned on field data).
- Results: `reports/metrics.json`, `reports/field_check.{json,md}`,
  `docs/report/05_evaluation_and_calibration.md`.

## DEC-015 — Phase 8 Grad-CAM: target layer, sampling, what is published, sanity checks (Phase 8)
- Context: the plan fixed the method (pytorch-grad-cam on the
  PyTorch C3 model) and the sampling rule (random + correct + wrong, never hand-picked), but left the target layer,
  sample sizes and output layout open. DEC-013 forbids any field-photo figure.
- Decision:
  - Library: `grad-cam==1.5.7` (pytorch-grad-cam, MIT; adds `ttach`; uses the already pinned
    `opencv-python-headless`).
  - Target layer `bn2` (named in `configs/explain.yaml`): the BatchNorm + SiLU after `conv_head`, output
    1280 x 7 x 7, the last spatial map before `global_pool` and the classifier. Rejected: `blocks.6` (320 channels,
    same 7 x 7 grid, one step less semantic); earlier blocks (finer grid but low-level features, weaker class
    specificity). Cost: one CAM cell covers 32 x 32 input pixels, so small lesions cannot be localized exactly.
  - Images: test split only, drawn from the saved one-time predictions `reports/eval/test_predictions_C3.csv`
    (no new metrics, nothing fitted): 8 random, 8 correct, 8 wrong (of 28), seed 42, one generator per group.
    Each image must be in the frozen `test.csv`, must not be under `data/field_samples/`, and its live prediction
    must equal the saved one (preprocessing parity, QR-04). Wrong predictions also get the true-class CAM.
  - Output: per-image overlays in `reports/figures/gradcam/` stay git-ignored (Phase 0 rule kept; 7.6 MB,
    rebuilt by `make gradcam`); the three galleries `reports/figures/gradcam_{random,correct,wrong}.png`,
    `reports/gradcam.{json,md}` and the mask check figure are committed.
  - Quantitative reading (heuristic): share of CAM mass inside a leaf mask (border-colour distance 40, chosen on
    seeded TRAIN images, never on test). Visual check: about 28 of 32 train masks right; on the 24 test images
    3 wrong-group masks are clearly wrong (corn leaves filling the frame, one dark leaf), so the share is only read
    for the random and correct groups. No test image is excluded by hand.
  - Saliency sanity check (model-parameter randomization, Adebayo et al. 2018): Spearman rank correlation between
    the C3 CAM and the CAM of a randomly initialized EfficientNet-B0 for the same class.
- Results: `reports/gradcam.md`, `docs/report/06_explainability.md`.

## DEC-016 — Serving model: fp32 ONNX; INT8 rejected; export and benchmark protocol (Phase 9)
- Decision (2026-12-27): **serve fp32 ONNX** (`models/C3-224-FULL.onnx`) and **stop INT8 work**. Taken on
  validation results only, before the exported models were run on the test split. It is not revisited after the
  test pass or the final benchmark, whatever they show.
- Rule (set before the work, unchanged): INT8 is served only if ALL hold against ONNX fp32: accuracy and macro-F1
  within 1 point, size >= 3x smaller, p95 >= 1.5x faster with 1 thread and with default threads.
- Comparison (all 8,155 validation images; differences in points and size ratio are vs ONNX fp32):

  | Model | Accuracy | Macro-F1 | Acc. / F1 difference | Size (MB) | Smaller by |
  |---|---|---|---|---|---|
  | PyTorch C3 | 0.9977 | 0.9966 | +0.00 / +0.00 | 16.52 | 1.01x |
  | **ONNX fp32 (served)** | 0.9977 | 0.9966 | +0.00 / +0.00 | 16.72 | 1.00x |
  | INT8 static, Percentile | 0.9387 | 0.9327 | -5.90 / -6.39 | 5.24 | 3.19x |
  | INT8 static, MinMax | 0.7002 | 0.6487 | -29.75 / -34.79 | 5.24 | 3.19x |
  | INT8 dynamic, Gemm/MatMul only | 0.9977 | 0.9966 | +0.00 / +0.00 | 16.57 | 1.01x |
  | INT8 dynamic, all layers | 0.0278 | 0.0123 | -96.98 / -98.43 | 4.61 | 3.63x |

  Sources: `reports/export_val.json`, `reports/int8_diagnosis.json`. Latency at decision time: no INT8 variant
  reached 1.5x over ONNX fp32 in either thread setting, and full dynamic INT8 was several times slower. Published
  latency comes only from the final benchmark run (`reports/benchmark.json`, `reports/optimization.md`).
- Final benchmark (added 2026-12-27, after the decision; 7 interleaved rounds, stable, p95 ms with 1 thread / default
  threads, AMD Ryzen 5 5625U): PyTorch 23.54 / 14.80; ONNX fp32 12.22 / 7.05 (1.93x / 2.10x faster than PyTorch);
  INT8 static MinMax 11.25 / 8.78; INT8 dynamic 78.42 / 135.38. It confirms that no measured INT8 variant reaches
  1.5x over ONNX fp32. The Percentile and Gemm/MatMul-only variants were not in this run.
- Test pass result (added 2026-12-27): ONNX fp32 0.9966 / 0.9944, identical predictions to PyTorch on all 8,151 images;
  INT8 static MinMax 0.6916 / 0.6407; INT8 dynamic 0.0272 / 0.0092. Decision unchanged.
- Benchmark protocol: 3 consecutive repeats were replaced by 7 interleaved rounds, because an earlier uncommitted
  check with other programs open was too noisy with default threads. A p95 spread (slowest / fastest round) above
  1.25x is reported as unstable.
- Cause: quantizing the **Conv** layers. Dynamic INT8 on every supported layer falls to chance level, while dynamic
  INT8 on Gemm/MatMul only (Conv left in fp32) gives the fp32 accuracy; the ONNX pre-processing step is not the
  cause (its output equals fp32 on 256 validation images). C3 is almost only Conv (81 Conv nodes, 1 Gemm), so
  leaving Conv in fp32 also removes nearly all the size gain (1.01x). For static INT8 the calibration method matters too:
  Percentile clipping recovers most of the MinMax loss but stays about 6 points below fp32. Not proven: which Conv
  layers are responsible (depthwise layers are a common suspect); this was not isolated.
- Trade-off accepted: the served file is **16.72 MB instead of 5.24 MB** (static INT8), i.e. 11.5 MB more to store
  and download. In return no accuracy is lost and there is no quantization risk; the size is acceptable for a
  server-side demo and API, where the model is loaded once.
- Rejected: static Percentile (about 6 points lost, speed target missed); partial INT8 (no size gain); more
  attempts such as quantization-aware training or per-layer exclusion (the speed target would still be far away on
  this CPU).
- Export settings (`configs/export.yaml`): opset 18, dynamic batch axis, logits output, `.sha256` per file. QR-05-01
  parity gate before any quantization. Static calibration on 300 seeded TRAIN images only.
- Test pass (QR-03, QR-05-02): `make evaluate-exported` runs once, after this decision is committed, on every exported file;
  the INT8 test drop is reported for completeness and selects nothing.
- Consequence: the INT8 goal of the project is recorded as not met.

## DEC-017 — Torch-free Grad-CAM, serving files and upload limits (Phase 10)
- Decision (2026-12-27): predictions come from the approved fp32 ONNX file (DEC-016), which stays unchanged. The
  heat map is computed without PyTorch at runtime, from a second ONNX file with the same weights.
- Precondition, confirmed in code: timm's `EfficientNet.forward_head` applies global average pooling, dropout (rate 0.0 and
  off in eval) and one linear layer after `bn2` (BatchNorm + SiLU); the approved ONNX graph ends in ReduceMean over H and W
  -> Reshape -> Gemm. `pooled_feature_tensor` refuses any other ending. Therefore the gradient of logit c is constant,
  w_ck / (h * w), and Grad-CAM = ReLU(sum_k w_ck / (h * w) * A_k) needs no backward pass.
- How: `scripts/build_serving.py` (`make serving-files`) copies the approved file and adds the `bn2` activation as the
  output `features` (`models/C3-224-FULL-explain.onnx`, 16.72 MB), and saves the classifier weights as `.npy`
  (loaded with `allow_pickle=False`). Nothing is re-exported from PyTorch, so the weights cannot differ.
- Check (`reports/cam_parity.json`, 32 seeded VALIDATION images, 17 predicted classes): max |logit diff| vs the approved file
  0.00e+00 (limit 1e-4); max |CAM diff| vs the Phase 8 pytorch-grad-cam map, normalized and before resizing,
  2.26e-06 (limit 1e-3). **Passed**, so the PyTorch fallback is not used. The script writes the manifest only if
  the check passes. Tests: `test_cam_matches_grad_cam_on_20_validation_images` (real files, skipped where they are
  absent, e.g. CI) and `test_cam_matches_grad_cam_synthetic` (random weights, runs everywhere).
- Rejected: PyTorch Grad-CAM in the demo (torch in the runtime image, slower); one file for both jobs (the approved file
  would no longer be the served one). Cost accepted: 16.7 MB more on disk and a second model run per explanation.
- Trust: `configs/serving.json` (generated, committed) pins the three files by SHA-256 and carries the classes, image size,
  saved temperature (1.220) and the field-check numbers shown in the demo.
- Upload limits (`configs/app.yaml`): JPEG/PNG only, 10 MB, 25 megapixels. A phone photo fits; decoded memory stays near
  75 MB. The pixel count is read from the header before decoding.
- EXIF orientation is NOT applied: the shared preprocessing never did, and all published metrics were measured that way
  (QR-04). A phone photo may therefore be shown and classified sideways; recorded as a limitation.
  **Superseded on 2026-12-27 (Phase 11):** `uploads.decode_upload` now applies the orientation once, for the demo and
  the API, before the shared preprocessing, which is unchanged. Without an EXIF tag the tensor is identical (tests; also
  300 of 300 seeded validation images, none of which has the tag), so the published metrics still hold.
- New dependency: gradio 6.34.0.
- Demo upload path (found while testing): Gradio checks that a file is in its upload folder only when the request carries
  its `meta` marker, so a hand-written request could make the demo open another image on the machine. `uploaded_path`
  now enforces the folder (`test_qr06_only_uploaded_files_can_be_read`, real HTTP). Gradio stores uploads under a hashed folder with
  a cleaned version of the user's file name (framework behaviour, a deviation from QR-06 "no user filenames on disk");
  `delete_cache` removes them after about 10 minutes. The API has no such storage. Gradio analytics and the "share" button
  (uploads to Hugging Face) are off.
- API scope: `/predict` returns the top-3 classes, model version, model time and the limitation note; the heat map is in
  the demo only. No authentication or rate limit: both servers listen on 127.0.0.1.

## DEC-018 — D-05: Render free web service instead of Hugging Face Spaces (Phase 11)
- Decision (2026-12-27): plan the public demo as a **Render free web service built from our Dockerfile**.
- Update (2026-12-29): the demo is online at <https://leafscan-wwth.onrender.com>.
- Context: the budget is $0. Hugging Face now says "Gradio and Docker Spaces run on compute and require a paid plan to create"
  (https://huggingface.co/docs/hub/spaces-overview, read 2026-12-27).
- Render free limits, from its official docs, read 2026-12-27:

| Item | Free plan | Source (render.com/docs/...) |
|---|---|---|
| Instance | 512 MB RAM, 0.1 CPU | `compute-plans`, `free` |
| Idle | stops after 15 minutes without traffic; waking takes "about one minute" | `free` |
| Hours | 750 instance hours per workspace and month, then suspended until next month | `free` |
| Outbound traffic | 5 GB per month (Hobby workspace); without a payment method services are suspended after that | `outbound-bandwidth`, `free` |
| Build | 500 minutes per month; build machine 2 CPU, 8 GB RAM, 16 GB disk | `build-pipeline` |
| Startup | a new deploy must pass its health check within 15 minutes | `health-checks` |
| Health check | must answer within 5 s; 15 s of failures stops traffic, 60 s restarts the instance | `health-checks` |
| Network | must listen on `0.0.0.0`; default port 10000, changed with `PORT` | `web-services` |
| Disk | temporary only: lost at every restart, deploy or stop | `free`, `deploys` |

- Not stated in the pages read, so to be checked at deploy time: an image size limit, whether swap exists, whether a
  payment card is asked for, whether the Dockerfile `HEALTHCHECK` is used, and an explicit "Docker works on the free plan"
  (Docker and the free plan are each documented; no example combines them).
- Option A: Render free. Option B: Hugging Face PRO ($9 per month). Option C: a Gradio Space on ZeroGPU (up to 2 are free).
- Trade-offs: A costs nothing and runs our own container, but has 0.1 CPU, 512 MB and cold starts. B breaks the budget. C is made
  for GPU apps, runs no Dockerfile and would add a dependency on Hugging Face's runtime.
- Model files: never in Git. The build downloads them from a GitHub Release and checks each one against the SHA-256 in the
  committed `configs/serving.json`; until a release exists, the build uses the local files with the same check.
- Result of the local check (added 2026-12-27; `--memory=512m --memory-swap=512m --cpus=0.1`, `reports/container.json`,
  `reports/container_stress.json`): image 218 MB compressed; ready after 42.3 s; memory peak 305 MiB after 20 predictions
  (three of 12 megapixels); p95 1.22 s for 256 px and 5.9 s for 12-megapixel photos; no out-of-memory stop. **It fits**, so no
  other option was needed. Not proven: the speed of Render's CPU, which is a different machine.
- Memory bug found by the stress test: decoding kept three full-size pictures (Pillow uses 4 bytes per pixel, so 100 MB each at
  25 megapixels; DEC-017's "near 75 MB" was too low). A rotated 25-megapixel photo reached 462 MiB and a second one stopped the
  container. `decode_upload` now frees each picture as soon as the next exists and the image sets two glibc `MALLOC_*`
  variables; the same kind of test now peaks at 443 MiB with five visitors at once. The upload limits did not change.
- The API now decodes and predicts one request at a time, for the same reason; the demo already did (Gradio queue, at most 10
  waiting).
- The demo is now served by uvicorn with a light `/health` route. Gradio's run history (it keeps past runs in the visitor's browser) is off.
- Runtime lock: `requirements-serve.txt` (55 packages with hashes, versions constrained to `requirements.txt`). No PyTorch.
- CI builds the image with stand-in model files (random weights, same names and checks), because the real ones are not in Git.

## DEC-020 — Local paths removed from the served ONNX files (before the public release)
- Decision (2026-12-27): remove the local paths from both ONNX files, metadata only, with proof and a backup.
- Context: PyTorch's exporter saves a stack trace per node (`pkg.torch.onnx.stack_trace`), which named folders of this machine
  1,307 times per file. Nothing reads it.
- Option A: delete that one field. Option B: shorten the paths in it. Chosen: A, because the text has no use, and without it an
  export no longer depends on the folder it runs in.
- How: `scripts/clean_onnx_metadata.py` (runs once, refuses a second run) -> `reports/onnx_metadata.json`. It replaces nothing unless
  all checks pass. Originals: `models/original/` (git-ignored).
- Proof: 167 weight tensors byte-identical in each file; everything except the removed field identical; logits and feature maps
  bit-identical on 500 seeded validation images. Exporting the checkpoint again gives the same three files, byte for byte.

  | File | SHA-256 before | SHA-256 after | MB before / after |
  |---|---|---|---|
  | `C3-224-FULL.onnx` | `e5ecb4c272a5…` | `8940ced55b9e…` | 16.72 / 16.47 |
  | `C3-224-FULL-explain.onnx` | `c9223032d901…` | `9f995a4bfb16…` | 16.72 / 16.47 |
  | `C3-224-FULL-cam-weights.npy` | `3b846964ba71…` | unchanged | 0.19 |

- Consequence: published size of the served file is now 16.47 MB. Static INT8 is 3.14x smaller than it instead of 3.19x (its own
  file was not cleaned); the 3x size goal and the INT8 decision (DEC-016) are unchanged. `benchmark.json`, `export_val.json` and
  the older records above keep the size measured at the time. No test-split or field evaluation was run again.
- `export_onnx` now removes the field itself (`test_exported_file_has_no_local_paths`).

## DEC-021 — Code license: MIT
- Decision (2026-12-27): MIT for the code (`LICENSE`). It does not cover the PlantVillage or PlantDoc images, the leaf photos
  inside the figures, or the model files (fine-tuned from Apache-2.0 timm weights on images whose license is unclear). The README
  and `data/README.md` say so.
