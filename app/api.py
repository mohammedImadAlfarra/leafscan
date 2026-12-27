"""LeafScan REST API (Phase 10, QR-06). Run with ``make api``."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from threading import Lock
from typing import Annotated, Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict

from app.common import (
    BodyLimit,
    limitation_note,
    load_model,
    load_settings,
    server_address,
    upload_limits,
)
from leafscan.serving import LeafScan
from leafscan.uploads import UploadError, decode_upload


class ClassProb(BaseModel):
    label: str
    prob: float


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    predictions: list[ClassProb]
    model_version: str
    latency_ms: float  # model time only
    note: str


class Health(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_version: str


def create_app(scan: LeafScan | None = None, settings: dict[str, Any] | None = None) -> FastAPI:
    """App factory; tests pass a tiny model, ``make api`` loads the real one once at startup."""
    cfg = settings or load_settings()
    limits = upload_limits(cfg)
    # FastAPI would run up to 40 predictions in parallel, each holding a decoded photo in memory.
    # The demo already runs one at a time (Gradio queue).
    one_at_a_time = Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.scan = scan or load_model(cfg)
        yield

    app = FastAPI(title="LeafScan API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(BodyLimit, max_bytes=limits.max_bytes + limits.body_overhead_bytes)

    @app.get("/health")
    def health(request: Request) -> Health:
        return Health(status="ok", model_version=request.app.state.scan.version)

    @app.post("/predict")
    def predict(request: Request, file: Annotated[UploadFile, File()]) -> PredictResponse:
        """Top classes with calibrated confidence for one JPEG or PNG leaf photo."""
        model: LeafScan = request.app.state.scan
        try:
            # One byte over the limit is enough to know the file is too large.
            data = file.file.read(limits.max_bytes + 1)
            with one_at_a_time:
                img = decode_upload(data, limits, file.content_type or "")
                top, ms = model.predict(model.prepare(img), cfg["top_k"])
        except UploadError as exc:
            raise HTTPException(exc.status, str(exc)) from None
        return PredictResponse(
            predictions=[ClassProb(label=p.label, prob=p.prob) for p in top],
            model_version=model.version,
            latency_ms=round(ms, 2),
            note=limitation_note(model),
        )

    return app


def main() -> None:
    host, port = server_address(load_settings(), "api_port")
    uvicorn.run("app.api:create_app", factory=True, host=host, port=port)


if __name__ == "__main__":
    main()
