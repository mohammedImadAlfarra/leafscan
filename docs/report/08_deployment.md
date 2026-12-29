# 8. Deployment

Local demo and API: Phase 10 (DEC-017). Container, CI and hosting plan: Phase 11 (DEC-018).
The demo is live on Render's free plan: <https://leafscan-wwth.onrender.com>. The instance sleeps after 15 minutes without use, so the
first load can take a minute or more. The measurements below are from local runs, not from Render.

## 8.1 What is served

The Gradio demo and the FastAPI service use the same code path: upload checks -> the shared `inference.preprocess` ->
the approved fp32 ONNX model (DEC-016) -> softmax with the saved temperature (T = 1.220) -> top-3 classes. PyTorch is not
imported by either app. `configs/serving.json` pins every model file by SHA-256; a changed file is refused at startup.

## 8.2 Heat map without PyTorch

After EfficientNet's last feature map A (`bn2`) come only global average pooling and one linear layer, so the gradient
used by Grad-CAM is the constant w_ck / (h * w). The heat map is therefore ReLU(sum_k w_ck / (h * w) * A_k), computed in
NumPy from a second ONNX file with the same weights that also returns A.

| Check on 32 seeded validation images (`reports/cam_parity.json`) | Largest difference | Limit |
|---|---|---|
| Logits vs the approved ONNX file | 0.00e+00 | 1e-4 |
| Normalized map vs Phase 8 Grad-CAM, before resizing | 2.26e-06 | 1e-3 |

## 8.3 Upload safety (QR-06)

JPEG and PNG only, 10 MB, 25 megapixels. The API stops reading the request body at the limit. The real type and the
pixel count are read from the file header before the full decode; corrupt files give 4xx, never 5xx. The EXIF
orientation is applied once, before the shared preprocessing, and then all metadata is dropped. The API never stores
uploads under user file names. Gradio keeps uploads in its own temporary folder (deleted after about 10 minutes); the
demo refuses any path outside that folder.

## 8.4 End-to-end API latency

Local HTTP, one request at a time, AMD Ryzen 5 5625U, 200 timed requests (`reports/api_latency.json`); target p95 <= 300 ms.

| Upload | p50 (ms) | p95 (ms) | Target met |
|---|---|---|---|
| PlantVillage photo, 256 x 256 | 11.4 | 16.5 | yes |
| Phone-like JPEG, 12 megapixels | 139.8 | 150.3 | yes |

For large photos most of the time goes to work outside the model (upload, decoding, resizing).

## 8.5 Container

One image runs the demo (default) or the API (`python -m app.api`). It is built in two stages from `python:3.11-slim` (pinned
by digest), installs only hash-pinned runtime wheels, contains no PyTorch, and runs as user 10001 without write access to the
code. It listens on `0.0.0.0` and on `PORT` (default 10000), and `/health` answers container and hosting checks.

Model files are not in Git. The build takes them from `models/`, or downloads them from `MODEL_BASE_URL` (the GitHub
Release), and stops if a SHA-256 differs from `configs/serving.json`. The app checks them again when it starts. The
download path was tested against a local web server, not against GitHub.

## 8.6 Under the free hosting limits

Render's free instance has 512 MB of memory and 0.1 CPU (DEC-018). The container ran locally with the same limits and no swap
(`make docker-check`, `make docker-stress`), on an AMD Ryzen 5 5625U.

| Measure | Result |
|---|---|
| Image size, compressed | 218 MB |
| Start until `/health` answers | 42.3 s |
| Program memory after start | 167 MiB |
| Memory peak after 20 predictions, three of them 12 megapixels | 305 MiB of 512 |
| Full visit, 256 px photo (n = 40): p50 / p95 | 1.0 / 1.22 s |
| Full visit, 12-megapixel photo (n = 10): p50 / p95 | 5.07 / 5.9 s |
| Memory peak, 25-megapixel photos, five visitors at once | 443 MiB of 512 |
| Longest wait, five visitors at once with 25-megapixel photos | 48.1 s |
| Slowest `/health` answer (Render's limit is 5 s) | 0.24 s |
| Out-of-memory stops | 0 |

A full visit is upload, queue, prediction and heat map. With 10 samples, the 12-megapixel p95 is practically the slowest
run. Render's CPU is a different machine, so its times will differ; memory use should be close.

## 8.7 CI

Three jobs on every push and pull request: ruff + mypy + pytest, gitleaks on the full history, and an image build with a
smoke test of the demo and the API. No job needs the dataset or the real model: the image job uses stand-in files with random
weights.
The first run on GitHub failed while installing packages, a problem the local checks (`uv`) had missed: with `pip`, the `--index-url` line in `requirements-dev.txt` cancelled the PyTorch index. That line is gone.
