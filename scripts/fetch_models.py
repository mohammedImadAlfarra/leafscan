"""Put the serving files next to their manifest, each one checked by SHA-256 (QR-07, DEC-018).

Used by the Docker build, standard library only. A file that is already there is kept if it matches
the manifest; a missing one is downloaded from ``--base-url`` (a GitHub Release). Any mismatch stops
the build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def fetch(manifest: Path, root: Path, base_url: str) -> None:
    for entry in json.loads(manifest.read_text())["files"].values():
        path = root / entry["path"]
        if path.exists():
            data, source = path.read_bytes(), "local file"
        elif base_url:
            url = f"{base_url.rstrip('/')}/{path.name}"
            if not url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
                raise SystemExit(f"refusing a download without https: {url}")
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(entry["bytes"] + 1)  # never more than expected
            source = "download"
        else:
            raise SystemExit(f"{path.name} is missing: provide it in models/ or set MODEL_BASE_URL")
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"{path.name} ({source}) does not match the SHA-256 in {manifest}")
        if source == "download":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(f"ok {path.name}: {source}, {len(data)} bytes, SHA-256 matches")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/serving.json"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--base-url", default="")
    args = parser.parse_args()
    fetch(args.manifest, args.root, args.base_url)


if __name__ == "__main__":
    sys.exit(main())
