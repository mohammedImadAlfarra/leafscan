# LeafScan

**Plant disease classification from one leaf photo: a calibrated top-3 answer, a heat map of where the model looked, and
fast inference on an ordinary CPU.**

> **Read this first.** LeafScan reaches **99.66%** accuracy on **lab photos** (one leaf, plain background). On **40 real field
> photos** it was right only **22.5%** of the time (9 of 40), often with high confidence. It is a study of careful
> evaluation and CPU serving, **not a diagnosis tool**.

**Live demo:** [leafscan-wwth.onrender.com](https://leafscan-wwth.onrender.com). The free instance sleeps after fifteen minutes without use,
so the first load can take a minute or more.

![LeafScan demo: a tomato leaf photo is uploaded, the top answer is Tomato Late blight, and a heat map shows where the model looked](docs/demo.gif)

*The live demo with a lab photo from the PlantVillage test split; waiting time is cut. Field photos are much harder (see below).*

## The problem

Naming a crop disease usually needs an expert, and an expert is not always near. A model that works from a single photo
could help, but published accuracy on clean lab images says little about photos taken in a field. This project asks three
questions:

1. How accurate is a small fine-tuned network when duplicate photos cannot leak between training and test?
2. How much of that accuracy is left on real field photos?
3. How fast can it run on a laptop CPU, without a GPU and without PyTorch at runtime?

## Results

All test numbers come from one frozen test split of 8,151 images, evaluated once per model.

| Model | Training | Test accuracy | Test macro-F1 |
|---|---|---|---|
| C0: always the largest class | none | 10.13% | 0.0048 |
| C1: MobileNetV3-Small, frozen backbone | 10% subset, laptop CPU | 92.70% | 0.9074 |
| **C3: EfficientNet-B0, fine-tuned** | full training split, free cloud GPU | **99.66%** | **0.9944** |

C1 and C3 differ in network, data and training, so the table shows progress, not the effect of one change.

**Lab against field.** The same C3 model on 40 field photos from 26 of the 38 classes:

| | Lab test split (n = 8,151) | Field photos (n = 40) |
|---|---|---|
| Top-1 correct | 99.66% | **22.5%** |
| Top-3 correct | not reported | 45.0% |
| Crop correct | not reported | 55.0% |

**Confidence.** Temperature scaling (T = 1.220, fitted on validation) lowers the test calibration error (ECE) from 0.0023 to
0.0015. This holds for lab photos only: on wrong field photos the mean confidence is still 0.69, and 6 of the 31 wrong
answers had a confidence of 0.90 or more.

![Confusion matrix of C3 on the test split](reports/figures/confusion_C3.png)

## How it works

```mermaid
flowchart TB
  subgraph train["Training and evaluation (offline)"]
    direction LR
    A["PlantVillage<br/>38 classes"] --> B["Quality checks and<br/>duplicate groups"]
    B --> C["Leakage-safe split<br/>frozen test set"]
    C --> D["Fine-tune<br/>EfficientNet-B0"]
    D --> E["Evaluation, calibration,<br/>field check, Grad-CAM"]
    D --> F["ONNX export<br/>and parity test"]
  end
  F --> G["fp32 ONNX files<br/>pinned by SHA-256"]
  subgraph serve["Serving (CPU, no PyTorch)"]
    direction LR
    U["Leaf photo"] --> V["Upload checks<br/>and safe decoding"]
    V --> P["Shared<br/>preprocessing"]
    P --> R["ONNX Runtime"]
    R --> S["Top 3 with calibrated<br/>confidence"]
    R --> H["Heat map<br/>(demo only)"]
  end
  G --> R
```

- **No leakage.** Photos of the same leaf are found with a perceptual hash and always stay in the same split
  (498 groups, 1,112 images). 54,283 images remain after the quality checks.
- **One preprocessing function** for evaluation, the demo and the API.
- **Heat map without PyTorch.** After the last feature map, EfficientNet-B0 has only average pooling and one linear layer,
  so Grad-CAM has a closed form. It matches the PyTorch reference to 2.3e-06 on 32 validation images.
- **Upload safety.** Size, real file type and pixel count are checked before decoding; broken files get a clear error.

## Where the model looks (Grad-CAM)

Test images only, chosen with a fixed random seed, not by hand. The number after each prediction is its calibrated
confidence. "C3" is the fine-tuned model.

**Correct predictions**

![Grad-CAM on correct test predictions](reports/figures/gradcam_correct.png)

**Wrong predictions** (left: evidence for the predicted class; right: evidence for the true class)

![Grad-CAM on wrong test predictions](reports/figures/gradcam_wrong.png)

The heat is mostly on the leaf, but not only: in the median correct example 65% of it is on the leaf, which covers 45% of
the image. The map has 7 x 7 cells, so it shows a region, not a single spot, and it does not prove why the model decided.

## PyTorch, ONNX and INT8

| Version | Size (MB) | Validation accuracy | Test accuracy | p95 latency, 1 thread (ms) | p95 latency, default threads (ms) |
|---|---|---|---|---|---|
| PyTorch | 16.52 | 99.77% | 99.66% | 23.54 | 14.80 |
| **ONNX fp32 (served)** | 16.47 | 99.77% | 99.66% | **12.22** | **7.05** |
| INT8 static, MinMax calibration | 5.24 | 70.02% | 69.16% | 11.25 | 8.78 |
| INT8 static, Percentile calibration | 5.24 | 93.87% | not run | not run | not run |
| INT8 dynamic, all layers | 4.61 | 2.78% | 2.72% | 78.42 | 135.38 |
| INT8 dynamic, linear layer only | 16.57 | 99.77% | not run | not run | not run |

Latency is the model call only, batch size 1, on an AMD Ryzen 5 5625U laptop CPU. ONNX fp32 is **1.93x** faster than PyTorch
with 1 thread and **2.10x** with default threads, and gives the same class on all 8,151 test images. After this file was
measured, 0.25 MB of exporter debug text was removed from it; its weights and outputs are identical.

**INT8 was rejected.** The goal was to lose at most 1 point of accuracy, shrink the file at least 3x and run at least 1.5x
faster than ONNX fp32. No version met all three. Quantizing the convolution layers destroys the accuracy; leaving them out
keeps the accuracy but saves almost no space, because the network is almost only convolutions.

**Complete requests.** The REST API answers a 256 x 256 photo in 16.5 ms at p95 and a 12-megapixel photo in 150.3 ms (laptop,
local HTTP, one request at a time).

**Small-server test.** The container was run locally with 512 MB of memory and 0.1 CPU, the size of a free hosting plan:

| Measure | Result |
|---|---|
| Image size, compressed | 218 MB |
| Start-up | 42.3 s |
| Peak memory after 20 predictions | 305 MiB |
| Complete demo visit at p95, 256 x 256 photo | 1.22 s |
| Complete demo visit at p95, 12-megapixel photo | 5.9 s |

## Run it

Tested on Linux (x86-64). You need `git`, `make` and [uv](https://docs.astral.sh/uv/); uv downloads Python 3.11 itself. Docker is
needed only for the container. Run all commands from the repository folder.

**What each part needs.** The dataset and the model files are not in Git.

| You want to | Dataset | Model files |
|---|---|---|
| Run the tests and checks | no | no |
| Try the container with a stand-in model | no | no |
| Run the real demo or API, local or Docker | no | yes: 3 files |
| Rebuild the splits and the data report | yes | no |
| Rebuild the figures, exports and benchmarks | yes | yes, with the PyTorch checkpoint |

The 3 files are `C3-224-FULL.onnx`, `C3-224-FULL-explain.onnx` and `C3-224-FULL-cam-weights.npy`. Get them from the
[latest release](https://github.com/mohammedImadAlfarra/leafscan/releases/latest) and put them in `models/`:

```bash
mkdir -p models
for f in C3-224-FULL.onnx C3-224-FULL-explain.onnx C3-224-FULL-cam-weights.npy; do
  curl -fL -o "models/$f" "https://github.com/mohammedImadAlfarra/leafscan/releases/latest/download/$f"
done
```

Their SHA-256 values are in `configs/serving.json`, and the app refuses to start with any other file.

### Local demo and API

```bash
make setup-serve   # small install: no PyTorch
make demo          # http://127.0.0.1:7860
make api           # http://127.0.0.1:8000/docs (in a second terminal)
curl -F "file=@leaf.jpg;type=image/jpeg" http://127.0.0.1:8000/predict
```

### Docker

```bash
make docker-build
docker run --rm -p 127.0.0.1:7860:10000 leafscan:local                        # demo: http://127.0.0.1:7860
docker run --rm -p 127.0.0.1:8000:10000 leafscan:local python -m app.api      # API:  http://127.0.0.1:8000/docs
```

No model files? This builds the same container with random weights. The pages work, but the answers mean nothing:

```bash
make setup
make docker-build-stub
docker run --rm -p 127.0.0.1:7860:10000 leafscan:stub
```

### Tests

```bash
make setup         # full install, with the CPU build of PyTorch
make check         # lint, types and tests
```

### Rebuild the results

```bash
make data          # downloads PlantVillage; needs a free Kaggle account and its API token
make quality       # image checks and duplicate groups
make splits        # the same frozen split, byte for byte
```

Then train C3 on a free GPU with `notebooks/colab_train.ipynb` and copy the checkpoint to `models/`. Then run,
in this order:

```bash
make export         # ONNX files and the parity test
make serving-files  # heat map files; pins the new files in configs/serving.json
make gradcam        # heat map figures
make benchmark      # takes several minutes; close other programs first
```

With the pinned versions and the same checkpoint, the export gave byte-identical files again on the development laptop. A newly
trained checkpoint gives different ones. These commands overwrite files in `reports/`, and speeds differ between machines. The test evaluation and the field check
run only once by design and refuse a second run. `make help` lists every command.

`make readme-check` compares every number in this file with the files in `reports/`.

## Limitations

- **Lab photos only.** 99.66% drops to 22.5% on field photos. The field sample is small: one photo is 2.5 points.
- **No "not a leaf" answer.** Any picture, even one without a plant, gets three of the 38 classes, possibly with high confidence.
- **Confidence is calibrated for lab photos only.** Do not trust it on other photos.
- **38 classes, 14 crops.** Orange and squash have no healthy class. The weakest class is corn gray leaf spot (F1 0.9404), mostly
  confused with northern leaf blight.
- **The background carries information.** A simple rule that sees only the image border reaches 20.7% accuracy, against 10.1%
  for always guessing the largest class, so shortcuts are possible.
- **Speed was measured on one laptop,** one request at a time, not under load. There is no login and no rate limit.

More detail: [limitations](docs/report/09_limitations.md).

## Report

The [full report](docs/report/README.md) covers the data, the split, training, evaluation, explainability, optimization,
deployment and lessons learned. Decisions are recorded in [docs/DECISIONS.md](docs/DECISIONS.md).

## Data credits and licenses

| Item | Source | License |
|---|---|---|
| Training and test images | PlantVillage: Hughes and Salathé (2015), [arXiv:1511.08060](https://arxiv.org/abs/1511.08060), from the Kaggle mirror `mohitsingh1804/plantvillage` | **Not clearly stated.** The mirror and the paper page give no license for the images. A related, augmented copy on [Mendeley Data](https://data.mendeley.com/datasets/tywbtsjrjv/1) is marked CC0 1.0 |
| Field photos | PlantDoc: Singh et al. (2020), [doi:10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196) | CC BY 4.0 for the dataset; the photos were collected from the internet, so their original rights are not verified |
| Pretrained weights | [timm](https://github.com/huggingface/pytorch-image-models), trained on ImageNet-1k | Apache-2.0 |
| Heat map method | Grad-CAM: Selvaraju et al. (2017), [arXiv:1610.02391](https://arxiv.org/abs/1610.02391) | paper |

The datasets are not redistributed here. The figures show a small number of PlantVillage images for illustration. No field photo
is shown anywhere, only totals.

**Code license:** [MIT](LICENSE). It covers the code only. It does **not** cover the datasets or any image, including the leaf photos
inside the figures: those keep the terms of their sources above. The model files are not covered either: they were fine-tuned from
the Apache-2.0 weights above on the PlantVillage images, whose license is unclear.
