"""What the API and the demo share: config, limits, the loaded model and the limitation note."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from fastapi import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from leafscan.serving import LeafScan
from leafscan.uploads import UploadLimits

ROOT = Path(__file__).resolve().parents[1]


def load_settings() -> dict[str, Any]:
    settings: dict[str, Any] = yaml.safe_load((ROOT / "configs/app.yaml").read_text())
    return settings


def load_model(settings: dict[str, Any]) -> LeafScan:
    """``LEAFSCAN_THREADS`` is set in the container: there ONNX Runtime sees all host cores, not the
    CPU share the container may use. Unset = the ONNX Runtime default."""
    threads = os.environ.get("LEAFSCAN_THREADS")
    return LeafScan(
        ROOT / settings["manifest"], root=ROOT, threads=int(threads) if threads else None
    )


def server_address(settings: dict[str, Any], port_key: str) -> tuple[str, int]:
    """Host and port: ``LEAFSCAN_HOST`` and ``PORT`` win over configs/app.yaml."""
    server = settings["server"]
    host = os.environ.get("LEAFSCAN_HOST") or server["host"]
    return host, int(os.environ.get("PORT") or server[port_key])


def upload_limits(settings: dict[str, Any]) -> UploadLimits:
    return UploadLimits(**settings["upload"])


def limitation_note(scan: LeafScan) -> str:
    """Field numbers come from the manifest, which copies reports/field_check.json (QR-08)."""
    field = scan.manifest["field_check"]
    return (
        "Trained on lab photos (one leaf, plain background). It is much weaker on real field "
        f"photos: {100 * field['top1_hit_rate']:.1f}% top-1 on our {field['n_photos']} field "
        "photos, and it can be confidently wrong. This is a demo, not a diagnosis tool."
    )


class BodyLimit:
    """Stops reading a request body once it passes ``max_bytes``, with or without Content-Length.

    Without it the whole upload would be received and spooled before the endpoint can refuse it.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        seen = 0

        async def limited() -> Message:
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > self.max_bytes:
                raise HTTPException(413, "request body too large", {"Connection": "close"})
            return message

        await self.app(scope, limited, send)
