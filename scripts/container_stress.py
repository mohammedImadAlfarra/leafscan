"""Largest accepted photos against the limited demo container -> reports/container_stress.json.

Phase 11, DEC-018. Synthetic pictures at the 25-megapixel limit, in the forms that need most memory
(EXIF rotation, progressive JPEG, PNG with alpha): each one alone, then five visitors at once.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from container_check import LIMITS, Watch, analyze, docker
from PIL import Image

SIZE = (5770, 4330)  # 24.98 megapixels; the limit is 25


def worst_photos() -> dict[str, bytes]:
    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)).resize(SIZE)
    blocks = base.convert("RGBA").resize((360, 270)).resize(SIZE, Image.Resampling.NEAREST)
    exif = Image.Exif()
    exif[0x0112] = 6

    def encode(img: Image.Image, fmt: str, **options: Any) -> bytes:
        buf = BytesIO()
        img.save(buf, fmt, **options)
        return buf.getvalue()

    return {
        "jpeg_rotated": encode(base, "JPEG", quality=85, exif=exif),
        "jpeg_progressive_rotated": encode(
            base, "JPEG", quality=80, progressive=True, subsampling=0, exif=exif
        ),
        "png_rgba": encode(blocks, "PNG"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="leafscan:local")
    args = parser.parse_args()
    photos = worst_photos()
    flags = [f"--{k}={v}" for k, v in LIMITS.items()]
    cid = docker("run", "-d", *flags, "-p", "127.0.0.1::10000", args.image).strip()
    try:
        url = "http://" + docker("port", cid, "10000").split()[0]
        cgroup = Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope")
        watch = Watch(cgroup, url)
        watch.start()
        for _ in range(400):
            try:
                httpx.get(f"{url}/health", timeout=60).raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(0.5)
        watch.probe = True

        def visit(name: str) -> float:
            with httpx.Client(base_url=url, timeout=300) as client:
                return round(analyze(client, photos[name]), 1)

        alone = {name: visit(name) for name in photos}
        peak_alone = watch.anon_peak
        with ThreadPoolExecutor(5) as pool:
            together = list(pool.map(visit, [*photos, *list(photos)[:2]]))
        watch.stop.set()
        events = dict(line.split() for line in (cgroup / "memory.events").read_text().splitlines())
        report = {
            "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "limits": LIMITS,
            "megapixels": round(SIZE[0] * SIZE[1] / 1e6, 2),
            "file_mb": {name: round(len(data) / 1e6, 1) for name, data in photos.items()},
            "alone_s": alone,
            "five_visitors_at_once_s": sorted(together),
            "memory_peak_alone_mib": round(peak_alone / 2**20),
            "memory_peak_mib": round(watch.anon_peak / 2**20),
            "oom_kills": int(events["oom_kill"]),
            "slowest_health_answer_s": round(max(watch.health_s), 2),
        }
    except BaseException:
        print(docker("inspect", "-f", "OOM={{.State.OOMKilled}} exit={{.State.ExitCode}}", cid))
        raise
    finally:
        docker("rm", "-f", cid)
    Path("reports/container_stress.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
