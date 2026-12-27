"""Phase 10 demo: same model path as the API, same upload checks, limitation always visible."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import gradio as gr
import httpx
import numpy as np
import pytest
import uvicorn
from PIL import Image

from app.common import load_settings, server_address
from app.gradio_app import analyze, build_demo, create_app, readable
from leafscan.inference import preprocess
from leafscan.serving import LeafScan

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scan(tiny_serving: Path) -> LeafScan:
    return LeafScan(tiny_serving / "serving.json", root=tiny_serving)


@pytest.fixture
def photo(tmp_path: Path) -> Path:
    arr = np.random.default_rng(5).integers(0, 256, (900, 700, 3), dtype=np.uint8)
    path = tmp_path / "leaf.png"
    Image.fromarray(arr).save(path)
    return path


def test_analyze_top3_and_heatmap(scan: LeafScan, photo: Path) -> None:
    classes, heatmap = analyze(str(photo), scan, load_settings())
    with Image.open(photo) as img:
        expected, _ = scan.predict(preprocess(img, scan.image_size)[None], 3)  # QR-04
    assert classes == {readable(p.label): p.prob for p in expected}
    assert heatmap.mode == "RGB" and heatmap.size == (498, 640)


def test_rotated_phone_photo_is_fixed_in_the_demo(scan: LeafScan, photo: Path) -> None:
    """Stored sideways with an EXIF tag: same classes as the upright photo, heat map upright."""
    settings = load_settings()
    exif = Image.Exif()
    exif[0x0112] = 6
    sideways = photo.with_name("phone.png")
    with Image.open(photo) as img:
        img.transpose(Image.Transpose.ROTATE_90).save(sideways, exif=exif)
    classes, heatmap = analyze(str(sideways), scan, settings)
    expected_classes, expected_heatmap = analyze(str(photo), scan, settings)
    assert classes == expected_classes
    np.testing.assert_array_equal(np.asarray(heatmap), np.asarray(expected_heatmap))


def test_qr06_demo_uses_the_same_upload_checks(scan: LeafScan, tmp_path: Path) -> None:
    settings = load_settings()
    bad = tmp_path / "x.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(gr.Error, match="not a readable"):
        analyze(str(bad), scan, settings)
    bad.write_bytes(b"\0" * (settings["upload"]["max_bytes"] + 1))
    with pytest.raises(gr.Error, match="larger than 10 MB"):
        analyze(str(bad), scan, settings)
    with pytest.raises(gr.Error, match="upload a leaf photo"):
        analyze(None, scan, settings)


def test_limitation_note_is_on_the_page(scan: LeafScan) -> None:
    demo = build_demo(scan, load_settings())
    text = " ".join(str(b.value) for b in demo.blocks.values() if isinstance(b, gr.Markdown))
    assert "22.5%" in text and "40 field" in text and "lab photos" in text
    assert "not a diagnosis tool" in text


@pytest.fixture
def served(scan: LeafScan) -> Iterator[httpx.Client]:
    """The app exactly as ``make demo`` and the container serve it, over real HTTP."""
    server = uvicorn.Server(
        uvicorn.Config(create_app(scan, load_settings()), port=0, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive(), "the demo did not start"
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
        yield client
    server.should_exit = True
    thread.join(20)


def test_qr06_only_uploaded_files_can_be_read(served: httpx.Client, photo: Path) -> None:
    """Real HTTP: a request naming another file on the machine is refused, an upload works."""

    def call(upload: dict[str, object]) -> str:
        event = served.post("/gradio_api/call/analyze", json={"data": [upload]}).json()["event_id"]
        return served.get(f"/gradio_api/call/analyze/{event}").text

    marker = {"meta": {"_type": "gradio.FileData"}}
    for extra in ({}, marker):  # without the marker Gradio itself does not check the folder
        assert "event: error" in call({"path": str(photo), **extra})
    (path,) = served.post("/gradio_api/upload", files={"files": photo.read_bytes()}).json()
    assert "event: complete" in call({"path": path, **marker})
    escape = f"{Path(path).parent}/{'../' * 12}{str(photo).lstrip('/')}"
    assert "event: error" in call({"path": escape})


def test_served_demo_health_page_and_body_limit(served: httpx.Client) -> None:
    assert served.get("/health").json() == {"status": "ok", "model_version": "tiny"}
    page = served.get("/")
    assert page.status_code == 200 and "LeafScan" in page.text
    config = served.get("/config").json()
    assert "runs" not in config["footer_links"]  # no run history of past photos
    big = b"\0" * (load_settings()["upload"]["max_bytes"] + 1)
    assert served.post("/gradio_api/upload", files={"files": big}).status_code == 413


def test_hosting_environment_wins_over_config(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings()
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("LEAFSCAN_HOST", raising=False)
    assert server_address(settings, "demo_port") == ("127.0.0.1", 7860)
    monkeypatch.setenv("PORT", "10000")
    monkeypatch.setenv("LEAFSCAN_HOST", "0.0.0.0")
    assert server_address(settings, "demo_port") == ("0.0.0.0", 10000)


def test_apps_do_not_import_torch() -> None:
    code = "import sys, app.api, app.gradio_app; print('torch' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert out.stdout.strip() == "False"
