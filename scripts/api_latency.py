"""End-to-end API latency over local HTTP (Phase 10, target p95 <= 300 ms, QR-10).

Output: reports/api_latency.json. Starts the real API in its own process and sends one request at a
time: upload, checks, decoding, preprocessing, model and JSON. Inputs are seeded VALIDATION photos,
as stored (256 x 256) and enlarged to a 12-megapixel JPEG to imitate a phone photo.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from leafscan.benchmark import cpu_info, latency_ms
from leafscan.config import load_config
from leafscan.export import seeded_images

TARGET_P95_MS = 300.0
WARMUP, RUNS, INPUTS = 20, 200, 10


def jpeg(path: str, size: tuple[int, int] | None) -> bytes:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    buf = BytesIO()
    (rgb.resize(size, Image.Resampling.BICUBIC) if size else rgb).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def main() -> None:
    cfg = load_config("configs/train.yaml")
    paths, _ = seeded_images(cfg.paths.processed_dir / "val.csv", INPUTS, cfg.seed + 3, 224)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "uvicorn", "app.api:create_app", "--factory"]
    server = subprocess.Popen([*cmd, "--port", str(port), "--log-level", "warning"])
    results: dict[str, Any] = {}
    try:
        with httpx.Client(base_url=url, timeout=30) as client:
            for _ in range(100):
                try:
                    version = client.get("/health").json()["model_version"]
                    break
                except httpx.TransportError:
                    time.sleep(0.2)
            else:
                raise RuntimeError("the API did not start")

            def send(data: Any) -> None:
                r = client.post("/predict", files={"file": ("leaf.jpg", data, "image/jpeg")})
                r.raise_for_status()

            for name, size in (("plantvillage_256px", None), ("phone_like_12mp", (4000, 3000))):
                files: list[Any] = [jpeg(p, size) for p in paths]
                r: dict[str, Any] = latency_ms(send, files, WARMUP, RUNS)
                r["mean_file_kb"] = sum(map(len, files)) / len(files) / 1000
                r["meets_target"] = r["p95_ms"] <= TARGET_P95_MS
                results[name] = r
                print(f"{name:20s} p50 {r['p50_ms']:.1f} ms  p95 {r['p95_ms']:.1f} ms")
    finally:
        server.terminate()
        server.wait(10)
    report = {
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": cpu_info(),
        "protocol": "localhost HTTP, one request at a time, default threads",
        "model_version": version,
        "target_p95_ms": TARGET_P95_MS,
        "results": results,
    }
    out: Path = cfg.paths.reports_dir / "api_latency.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
