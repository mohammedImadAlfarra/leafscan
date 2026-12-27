"""Phase 10 API and upload safety (QR-04, QR-06)."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from app.api import create_app
from leafscan.inference import preprocess
from leafscan.serving import LeafScan
from leafscan.uploads import UploadError, UploadLimits, decode_upload

SETTINGS = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/app.yaml").read_text())
LIMITS = UploadLimits(**SETTINGS["upload"])


def picture(fmt: str = "PNG", size: tuple[int, int] = (80, 60), mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(3)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr).convert(mode).save(buf, fmt)
    return buf.getvalue()


def png_header(width: int, height: int) -> bytes:
    """A tiny PNG that claims huge dimensions (decompression bomb shape)."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (
            struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"\0" * 100))
        + chunk(b"IEND", b"")
    )


@pytest.fixture
def scan(tiny_serving: Path) -> LeafScan:
    return LeafScan(tiny_serving / "serving.json", root=tiny_serving)


@pytest.fixture
def client(scan: LeafScan) -> Iterator[TestClient]:
    # raise_server_exceptions=False: an unhandled error shows up as 500, as for a real client
    with TestClient(create_app(scan), raise_server_exceptions=False) as c:
        yield c


def post(client: TestClient, data: bytes, mime: str = "image/png", name: str = "leaf.png") -> Any:
    return client.post("/predict", files={"file": (name, data, mime)})


def test_predict_returns_top3_calibrated_with_note(client: TestClient, scan: LeafScan) -> None:
    r = post(client, picture())
    assert r.status_code == 200
    body = r.json()
    img = Image.open(BytesIO(picture()))
    expected, _ = scan.predict(preprocess(img, scan.image_size)[None], 3)  # QR-04
    assert [p["label"] for p in body["predictions"]] == [p.label for p in expected]
    assert body["predictions"][0]["prob"] == pytest.approx(expected[0].prob, abs=1e-6)
    assert body["model_version"] == "tiny" and body["latency_ms"] >= 0
    assert "22.5%" in body["note"] and "not a diagnosis tool" in body["note"]
    assert client.get("/health").json() == {"status": "ok", "model_version": "tiny"}


@pytest.mark.parametrize(("fmt", "mode"), [("JPEG", "RGB"), ("JPEG", "L"), ("PNG", "RGBA")])
def test_common_image_modes_accepted(client: TestClient, fmt: str, mode: str) -> None:
    assert post(client, picture(fmt, mode=mode), f"image/{fmt.lower()}").status_code == 200


def test_qr06_01_oversize_file_refused(client: TestClient) -> None:
    r = post(client, picture() + b"\0" * LIMITS.max_bytes)
    assert r.status_code == 413


def test_qr06_01_body_is_cut_off_while_streaming(client: TestClient) -> None:
    """No Content-Length header (chunked upload): reading stops soon after the limit."""
    sent = 0

    def endless() -> Iterator[bytes]:
        nonlocal sent
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n'
        yield b"Content-Type: image/png\r\n\r\n"
        while sent < 3 * LIMITS.max_bytes:
            sent += 1_000_000
            yield b"\0" * 1_000_000

    r = client.post(
        "/predict", content=endless(), headers={"Content-Type": "multipart/form-data; boundary=b"}
    )
    assert r.status_code == 413


def test_qr06_01_too_many_pixels_refused_before_decoding(client: TestClient) -> None:
    assert post(client, png_header(6000, 6000)).status_code == 413  # 36 MP, over our limit
    assert post(client, png_header(60000, 60000)).status_code == 413  # over Pillow's bomb limit


@pytest.mark.parametrize(
    ("data", "mime", "status"),
    [
        (b"hello", "text/plain", 415),
        (picture("GIF"), "image/gif", 415),
        (picture("JPEG"), "image/png", 415),  # content does not match the declared type
        (b"%PDF-1.7 not an image", "image/png", 422),
        (picture("GIF"), "image/png", 422),  # only the JPEG and PNG decoders may run
        (b"", "image/png", 422),
    ],
)
def test_qr06_02_non_images_refused(
    client: TestClient, data: bytes, mime: str, status: int
) -> None:
    assert post(client, data, mime).status_code == status


def test_qr06_03_corrupt_images_refused(client: TestClient) -> None:
    for fmt in ("PNG", "JPEG"):
        whole = picture(fmt, size=(300, 200))
        assert post(client, whole[: len(whole) // 2], f"image/{fmt.lower()}").status_code == 422
    rng = np.random.default_rng(0)
    for _ in range(60):  # random byte damage never becomes a 500
        broken = bytearray(picture("PNG" if rng.random() < 0.5 else "JPEG"))
        for pos in rng.integers(0, len(broken), 8):
            broken[pos] = int(rng.integers(0, 256))
        assert post(client, bytes(broken)).status_code in (200, 415, 422, 413)


def test_missing_file_is_422_and_errors_leak_nothing(client: TestClient) -> None:
    assert client.post("/predict").status_code == 422
    detail = post(client, b"junk", name="../../etc/passwd").json()["detail"]
    assert detail == "not a readable JPEG or PNG image"


def test_decoded_image_is_plain_rgb_without_metadata() -> None:
    buf = BytesIO()
    exif = Image.Exif()
    exif[0x010E] = "secret"
    Image.new("RGB", (8, 8)).save(buf, "JPEG", exif=exif)
    img = decode_upload(buf.getvalue(), LIMITS, "image/jpeg")
    assert img.mode == "RGB" and "secret" not in str(dict(img.getexif()))
    with pytest.raises(UploadError):
        decode_upload(b"x", LIMITS)


# What a camera stores for each EXIF orientation when the upright picture is ``u`` (H, W, 3).
STORED = {
    1: lambda u: u,
    2: lambda u: u[:, ::-1],
    3: lambda u: u[::-1, ::-1],
    4: lambda u: u[::-1],
    5: lambda u: u.transpose(1, 0, 2),
    6: lambda u: np.rot90(u, 1),  # phone held upright: the viewer turns it 90 degrees clockwise
    7: lambda u: u[::-1, ::-1].transpose(1, 0, 2),
    8: lambda u: np.rot90(u, -1),
}


def rotated_png(upright: np.ndarray, orientation: int) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = BytesIO()
    stored = np.ascontiguousarray(STORED[orientation](upright))
    Image.fromarray(stored).save(buf, "PNG", exif=exif)
    return buf.getvalue()


@pytest.mark.parametrize("orientation", sorted(STORED))
def test_exif_orientation_is_applied_once(orientation: int) -> None:
    u = np.random.default_rng(4).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    img = decode_upload(rotated_png(u, orientation), LIMITS)
    np.testing.assert_array_equal(np.asarray(img), u)
    assert 0x0112 not in img.getexif()  # nothing later can turn it a second time


def test_rotated_photo_gets_the_same_api_answer(client: TestClient) -> None:
    u = np.random.default_rng(4).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    answers = [post(client, rotated_png(u, o)).json()["predictions"] for o in (1, 3, 6, 8)]
    assert all(a == answers[0] for a in answers)


@pytest.mark.parametrize(
    ("fmt", "mode"), [("JPEG", "RGB"), ("JPEG", "L"), ("JPEG", "CMYK"), ("PNG", "RGBA")]
)
def test_image_without_exif_gives_the_identical_tensor(fmt: str, mode: str) -> None:
    """The published metrics stay valid: without EXIF nothing changes before ``preprocess``."""
    data = picture(fmt, size=(300, 200), mode=mode)
    with Image.open(BytesIO(data)) as img:
        expected = preprocess(img, 224)
    np.testing.assert_array_equal(preprocess(decode_upload(data, LIMITS), 224), expected)


def test_broken_or_unknown_orientation_is_ignored() -> None:
    img = Image.new("RGB", (8, 4))
    for exif in (b"Exif\0\0garbage", b"Exif\0\0II*\0\x08\0\0\0\xff\xff"):
        buf = BytesIO()
        img.save(buf, "JPEG", exif=exif)
        assert decode_upload(buf.getvalue(), LIMITS).size == (8, 4)
    tagged = Image.Exif()
    tagged[0x0112] = 99
    buf = BytesIO()
    img.save(buf, "JPEG", exif=tagged)
    assert decode_upload(buf.getvalue(), LIMITS).size == (8, 4)
