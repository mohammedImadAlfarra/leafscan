"""LeafScan demo (Phase 10, DEC-017). Run with ``make demo``.

Top-3 classes with calibrated confidence, a heat map and the field-photo limitation. No PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr
import uvicorn
from fastapi import FastAPI
from gradio.utils import get_upload_folder
from PIL import Image

from app.common import (
    BodyLimit,
    limitation_note,
    load_model,
    load_settings,
    server_address,
    upload_limits,
)
from leafscan.serving import LeafScan, heatmap_overlay
from leafscan.uploads import UploadError, decode_upload

HEATMAP_HELP = (
    "Red areas raised the score of the first class the most. The map is coarse (7 x 7 cells) and "
    "shows where the model looked, not why, and not that the answer is right."
)


def readable(label: str) -> str:
    """``Tomato___Late_blight`` -> ``Tomato: Late blight``."""
    crop, _, disease = label.partition("___")
    return f"{crop.replace('_', ' ')}: {disease.replace('_', ' ')}"


def uploaded_path(upload: dict[str, Any] | None) -> str | None:
    """Path of a real upload, or an error for any other file on this machine.

    Gradio checks the folder itself only when the request carries its ``meta`` marker, so a
    hand-written request could otherwise name any local image. ``resolve`` defeats ``..`` and links.
    """
    if not upload or not upload.get("path"):
        return None
    path = Path(upload["path"]).resolve()
    if not path.is_relative_to(Path(get_upload_folder()).resolve()) or not path.is_file():
        raise gr.Error("this file was not uploaded here")
    return str(path)


def analyze(
    path: str | None, scan: LeafScan, settings: dict[str, Any]
) -> tuple[dict[str, float], Image.Image]:
    """Uploaded file -> (top classes with calibrated confidence, heat map over the photo)."""
    if path is None:
        raise gr.Error("Please upload a leaf photo first.")
    limits = upload_limits(settings)
    with Path(path).open("rb") as fh:
        data = fh.read(limits.max_bytes + 1)
    try:
        img = decode_upload(data, limits)
    except UploadError as exc:
        raise gr.Error(str(exc)) from None
    x = scan.prepare(img)
    top, _ = scan.predict(x, settings["top_k"])
    cam = scan.cam(x, top[0].label)
    img.thumbnail((640, 640))  # display size only; the model already has its own input
    shown = heatmap_overlay(img, cam, settings["overlay_image_weight"])
    return {readable(p.label): p.prob for p in top}, shown


def build_demo(scan: LeafScan, settings: dict[str, Any]) -> gr.Blocks:
    limits = upload_limits(settings)

    def run(upload: dict[str, Any] | None) -> tuple[dict[str, float], Image.Image]:
        return analyze(uploaded_path(upload), scan, settings)

    # No usage analytics; uploaded files are removed from Gradio's temp folder after 10 minutes.
    with gr.Blocks(title="LeafScan", analytics_enabled=False, delete_cache=(600, 600)) as demo:
        gr.Markdown("# LeafScan\nCrop and disease from one leaf photo (38 PlantVillage classes).")
        gr.Markdown(f"> **Please read:** {limitation_note(scan)}", elem_id="limitation")
        with gr.Row():
            with gr.Column():
                photo = gr.Image(sources=["upload"], label="Leaf photo")
                gr.Markdown(
                    f"JPEG or PNG, up to {limits.max_bytes / 1e6:.0f} MB and "
                    f"{limits.max_pixels / 1e6:.0f} megapixels."
                )
                button = gr.Button("Analyze", variant="primary")
            with gr.Column():
                classes = gr.Label(
                    num_top_classes=settings["top_k"], label="Top 3 (calibrated confidence)"
                )
                # No "share" button: it would send the user's photo to Hugging Face.
                heatmap = gr.Image(
                    label="Where the model looked",
                    interactive=False,
                    format="png",
                    buttons=["download", "fullscreen"],
                )
                gr.Markdown(HEATMAP_HELP)
        # preprocess=False: Gradio does not open the file, so untrusted bytes are decoded only by
        # our checks (QR-06); ``uploaded_path`` makes sure it is an upload.
        button.click(
            run, inputs=photo, outputs=[classes, heatmap], preprocess=False, api_name="analyze"
        )
    # One prediction at a time (memory); a few visitors may wait, more get a "queue full" message.
    demo.queue(default_concurrency_limit=1, max_size=settings["server"]["demo_queue"])
    return demo


def create_app(scan: LeafScan | None = None, settings: dict[str, Any] | None = None) -> FastAPI:
    """The demo page at ``/`` plus a light ``/health`` for container and hosting checks."""
    cfg = settings or load_settings()
    limits = upload_limits(cfg)
    model = scan or load_model(cfg)
    app = FastAPI(title="LeafScan demo", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(BodyLimit, max_bytes=limits.max_bytes + limits.body_overhead_bytes)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "model_version": model.version}

    return gr.mount_gradio_app(
        app,
        build_demo(model, cfg),
        path="/",
        max_file_size=limits.max_bytes,
        show_error=False,  # our gr.Error messages are always shown; internal ones are not
        run_history=False,  # do not keep past photos
        theme=gr.themes.Default(font=["system-ui", "sans-serif"], font_mono=["monospace"]),
    )


def main() -> None:
    settings = load_settings()
    host, port = server_address(settings, "demo_port")
    uvicorn.run(create_app(settings=settings), host=host, port=port)


if __name__ == "__main__":
    main()
