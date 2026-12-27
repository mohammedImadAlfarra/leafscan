"""Shared fixtures: a tiny synthetic project (no downloads, CPU, seconds)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image


@pytest.fixture
def tiny_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Mini repo: 3 classes x 8 images (4 train, 2 val, 2 test) at 40 px, tiny backbone config."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    classes = ["Apple___healthy", "Corn_(maize)___healthy", "Tomato___Late_blight"]
    rows: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for c, label in enumerate(classes):
        (tmp_path / "data/raw" / label).mkdir(parents=True)
        for i in range(8):
            arr = np.full((40, 40, 3), 60 * c, dtype=np.uint8) + rng.integers(
                0, 20, (40, 40, 3), dtype=np.uint8
            )
            path = f"data/raw/{label}/{i}.png"
            Image.fromarray(arr).save(path)
            split = "train" if i < 4 else "val" if i < 6 else "test"
            rows[split].append(f"{path},{label},g{c}{i},x")
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    (processed / "classes.json").write_text(json.dumps(classes))
    for name, lines in rows.items():
        (processed / f"{name}.csv").write_text(
            "path,label,group_id,sha256\n" + "\n".join(lines) + "\n"
        )
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/train.yaml").read_text())
    cfg["input"]["image_size"] = 32
    cfg["loader"] = {"batch_size": 4, "num_workers": 0}
    cfg["train"]["conditions"]["C1"] = {
        "backbone": "mobilenetv3_small_050",
        "trainable_blocks": 0,
        "pretrained": False,
    }
    cfg["train"].update({"epochs": 2, "early_stopping_patience": 5})
    cfg["mlflow"] = {
        "tracking_uri": f"sqlite:///{tmp_path}/mlruns/mlflow.db",
        "artifact_root": "mlruns/artifacts",
    }
    (tmp_path / "mlruns").mkdir()
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path


@pytest.fixture(scope="session")
def _tiny_serving_files(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Random-weight EfficientNet-B0 with 5 classes exported as the demo/API expect it."""
    import torch

    from leafscan.export import export_onnx, export_with_features
    from leafscan.integrity import sha256_bytes
    from leafscan.model import create_model

    root = tmp_path_factory.mktemp("serving")
    torch.manual_seed(0)
    model = create_model("efficientnet_b0", 5, pretrained=False).eval()
    names = {"predict": "m.onnx", "explain": "m-explain.onnx", "cam_weights": "w.npy"}
    export_onnx(model, root / names["predict"], 64, opset=18)
    weights = export_with_features(root / names["predict"], root / names["explain"])
    np.save(root / names["cam_weights"], weights, allow_pickle=False)
    manifest = {
        "model_version": "tiny",
        "image_size": 64,
        "temperature": 2.0,
        "field_check": {"n_photos": 40, "top1_hit_rate": 0.225},
        "files": {k: {"path": v, "sha256": sha256_bytes(root / v)} for k, v in names.items()},
        "classes": [f"Crop{i}___Disease_{i}" for i in range(5)],
    }
    (root / "serving.json").write_text(json.dumps(manifest))
    return root


@pytest.fixture
def tiny_serving(_tiny_serving_files: Path, tmp_path: Path) -> Path:
    """A private copy, so a test may tamper with the files."""
    return Path(shutil.copytree(_tiny_serving_files, tmp_path / "serving"))
