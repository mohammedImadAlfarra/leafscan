"""Phase 11: model files for the image, checked by SHA-256, and what may enter a build (DEC-018)."""

from __future__ import annotations

import functools
import json
import re
import shutil
import sys
import threading
from collections.abc import Iterator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from leafscan.serving import LeafScan

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_models import fetch  # noqa: E402
from make_stub_models import write_stub  # noqa: E402


@pytest.fixture
def stub(tmp_path: Path) -> Path:
    write_stub(tmp_path / "stub")
    return tmp_path / "stub"


@pytest.fixture
def release(stub: Path) -> Iterator[str]:
    """A local web server in the role of a GitHub Release (flat list of files)."""
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(stub / "models"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_stub_files_work_like_the_real_ones(stub: Path) -> None:
    scan = LeafScan(stub / "configs/serving.json", root=stub, threads=1)
    x = scan.prepare(Image.new("RGB", (50, 40), "green"))
    top, _ = scan.predict(x, 3)
    assert len(top) == 3 and len(scan.classes) == 38 and scan.version == "stub-random-weights"
    assert scan.cam(x, top[0].label).shape == (7, 7)
    with pytest.raises(SystemExit, match="refusing"):
        write_stub(ROOT)


def test_qr07_missing_files_are_downloaded_and_checked(
    stub: Path, release: str, tmp_path: Path
) -> None:
    root = tmp_path / "image"
    fetch(stub / "configs/serving.json", root, release)
    LeafScan(stub / "configs/serving.json", root=root)
    with pytest.raises(SystemExit, match="MODEL_BASE_URL"):
        fetch(stub / "configs/serving.json", tmp_path / "empty", "")
    with pytest.raises(SystemExit, match="https"):
        fetch(stub / "configs/serving.json", tmp_path / "empty", "http://example.com")


def test_qr07_changed_files_stop_the_build(stub: Path, release: str, tmp_path: Path) -> None:
    manifest = stub / "configs/serving.json"
    local = tmp_path / "local"
    shutil.copytree(stub / "models", local / "models")
    target = stub / "models/C3-224-FULL-cam-weights.npy"
    np.save(target, np.zeros((38, 8), dtype=np.float32))  # served by the "release"
    with pytest.raises(SystemExit, match="does not match"):
        fetch(manifest, tmp_path / "image", release)
    assert not (tmp_path / "image/models" / target.name).exists()
    shutil.copy(target, local / "models")
    with pytest.raises(SystemExit, match="does not match"):
        fetch(manifest, local, "")


def test_container_lock_is_runtime_only_and_matches_the_main_lock() -> None:
    def pins(name: str) -> dict[str, str]:
        text = (ROOT / name).read_text()
        return dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s\\;]+)", text, re.M))

    serve, main = pins("requirements-serve.txt"), pins("requirements.txt")
    assert serve and all(main[name] == version for name, version in serve.items())
    banned = {"torch", "torchvision", "timm", "mlflow", "albumentations", "onnx", "scikit-learn"}
    assert not banned & set(serve)


def test_only_manifest_models_may_enter_the_build() -> None:
    lines = (ROOT / ".dockerignore").read_text().split("\n")
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules[0] == "*"  # allow-list
    files = json.loads((ROOT / "configs/serving.json").read_text())["files"].values()
    assert {r[1:] for r in rules if r.startswith("!models")} == {f["path"] for f in files}
