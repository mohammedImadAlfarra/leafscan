"""Demo container under the hosting limits (Phase 11, DEC-018, QR-10) -> reports/container.json.

Starts the image with Render's free limits (512 MB without swap, 0.1 CPU) and uses the demo as a
browser does: upload, start ``analyze``, wait for the result. Photos are seeded VALIDATION images,
as stored (256 x 256) and enlarged to a 12-megapixel JPEG. Memory is read from the container's
cgroup on the host, so measuring takes nothing from the container's CPU share.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

from leafscan.benchmark import cpu_info
from leafscan.config import load_config
from leafscan.export import seeded_images

LIMITS = {"memory": "512m", "memory-swap": "512m", "cpus": "0.1"}  # render.com/docs/compute-plans
HEALTH_LIMIT_S = 5.0  # render.com/docs/health-checks
START_LIMIT_S = 900.0


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout


def jpeg(path: str, size: tuple[int, int] | None) -> bytes:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    buf = BytesIO()
    (rgb.resize(size, Image.Resampling.BICUBIC) if size else rgb).save(buf, "JPEG", quality=92)
    return buf.getvalue()


class Watch(threading.Thread):
    """Samples program memory (cgroup ``anon``) and, once started, the /health response time."""

    def __init__(self, cgroup: Path, url: str) -> None:
        super().__init__(daemon=True)
        self.cgroup, self.url = cgroup, url
        self.anon_peak, self.health_s = 0, [0.0]
        self.probe, self.stop = False, threading.Event()

    def run(self) -> None:
        next_probe = 0.0
        while not self.stop.wait(0.05):
            try:
                stat = (self.cgroup / "memory.stat").read_text()
            except OSError:
                return  # container gone
            self.anon_peak = max(self.anon_peak, int(stat.split("anon ", 1)[1].split()[0]))
            if self.probe and time.monotonic() >= next_probe:
                threading.Thread(target=self.health, daemon=True).start()
                next_probe = time.monotonic() + 5

    def health(self) -> None:
        t0 = time.monotonic()
        try:
            httpx.get(f"{self.url}/health", timeout=60).raise_for_status()
        except httpx.HTTPError:
            self.health_s.append(float("inf"))
            return
        self.health_s.append(time.monotonic() - t0)


def analyze(client: httpx.Client, photo: bytes) -> float:
    """One full visit after the page is open: upload, queue, prediction, heat map. Seconds."""
    t0 = time.monotonic()
    (path,) = client.post("/gradio_api/upload", files={"files": ("leaf.jpg", photo)}).json()
    body = {"data": [{"path": path, "meta": {"_type": "gradio.FileData"}}]}
    event = client.post("/gradio_api/call/analyze", json=body).json()["event_id"]
    result = client.get(f"/gradio_api/call/analyze/{event}").text
    if "event: complete" not in result:
        raise RuntimeError(f"prediction failed: {result[:300]}")
    return time.monotonic() - t0


def summary(seconds: list[float]) -> dict[str, float]:
    p50, p95 = np.percentile(seconds, [50, 95])
    return {
        "n": len(seconds),
        "p50_s": round(float(p50), 2),
        "p95_s": round(float(p95), 2),
        "max_s": round(max(seconds), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="leafscan:local")
    parser.add_argument("--small", type=int, default=40, help="256 px predictions")
    parser.add_argument("--large", type=int, default=10, help="12-megapixel predictions")
    parser.add_argument("--out", type=Path, default=Path("reports/container.json"))
    args = parser.parse_args()
    cfg = load_config("configs/train.yaml")
    paths, _ = seeded_images(cfg.paths.processed_dir / "val.csv", 10, cfg.seed + 3, 224)
    small, large = [jpeg(p, None) for p in paths], [jpeg(p, (4000, 3000)) for p in paths[:3]]

    flags = [f"--{k}={v}" for k, v in LIMITS.items()]
    t0 = time.monotonic()
    cid = docker("run", "-d", *flags, "-p", "127.0.0.1::10000", args.image).strip()
    try:
        url = "http://" + docker("port", cid, "10000").split()[0]
        cgroup = Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope")
        watch = Watch(cgroup, url)
        watch.start()
        while True:
            try:
                httpx.get(f"{url}/health", timeout=60).raise_for_status()
                break
            except httpx.HTTPError:
                if docker("inspect", "-f", "{{.State.Running}}", cid).strip() != "true":
                    raise RuntimeError(f"container stopped:\n{docker('logs', cid)}") from None
                if time.monotonic() - t0 > START_LIMIT_S:
                    raise
                time.sleep(0.25)
        startup = time.monotonic() - t0
        idle = watch.anon_peak
        print(f"ready after {startup:.1f} s, program memory {idle / 2**20:.0f} MiB", flush=True)
        watch.probe = True
        with httpx.Client(base_url=url, timeout=300) as client:
            t1 = time.monotonic()
            client.get("/").raise_for_status()
            page = time.monotonic() - t1
            # The first 20 predictions include 12-megapixel photos: the memory check.
            first = [large[0] if i in (5, 12, 19) else small[i % 10] for i in range(20)]
            times: dict[str, list[float]] = {"small": [], "large": []}
            for photo in first:
                times["large" if photo is large[0] else "small"].append(analyze(client, photo))
            after_20 = {
                "program_mib": round(watch.anon_peak / 2**20),
                "with_file_cache_mib": round(int((cgroup / "memory.peak").read_text()) / 2**20),
            }
            print(f"20 predictions: {after_20}", flush=True)
            for i in range(args.small - len(times["small"])):
                times["small"].append(analyze(client, small[i % 10]))
            for i in range(args.large - len(times["large"])):
                times["large"].append(analyze(client, large[i % 3]))
        events = dict(line.split() for line in (cgroup / "memory.events").read_text().splitlines())
        state = json.loads(docker("inspect", "-f", "{{json .State}}", cid))
        report: dict[str, Any] = {
            "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "machine": cpu_info(),
            "limits": LIMITS,
            "protocol": "real HTTP to the demo, one visitor at a time: upload + analyze + heat map",
            "image_mb": round(int(docker("image", "inspect", "-f", "{{.Size}}", args.image)) / 1e6),
            "startup_s": round(startup, 1),
            "first_page_s": round(page, 2),
            "memory_after_start_mib": round(idle / 2**20),
            "memory_peak_after_20_predictions": after_20,
            "memory_peak_whole_run_mib": round(watch.anon_peak / 2**20),
            "oom_kills": int(events["oom_kill"]),
            "docker_health": state["Health"]["Status"],
            "plantvillage_256px": summary(times["small"]),
            "phone_like_12mp": summary(times["large"]),
            "slowest_health_answer_s": round(max(watch.health_s), 2),
            "health_answers_within_5s": max(watch.health_s) <= HEALTH_LIMIT_S,
        }
        watch.stop.set()
    except BaseException:
        print(docker("logs", "--tail", "30", cid))
        print(
            docker("inspect", "-f", "OOMKilled={{.State.OOMKilled}} exit={{.State.ExitCode}}", cid)
        )
        raise
    finally:
        docker("rm", "-f", cid)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
