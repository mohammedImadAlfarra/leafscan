"""Validation and safe decoding of untrusted uploads, shared by the API and the demo (QR-06)."""

from __future__ import annotations

import struct
import warnings
from dataclasses import dataclass
from io import BytesIO

from PIL import Image

FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}

ORIENTATION_TAG = 0x0112
# EXIF orientation -> the operation that turns the stored pixels upright (1 = already upright).
UPRIGHT = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


class UploadError(ValueError):
    """A refused upload; ``status`` is the HTTP code, the message is safe to show to the user."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class UploadLimits:
    max_bytes: int
    max_pixels: int
    body_overhead_bytes: int = 0


def upright(img: Image.Image) -> Image.Image:
    """Apply the EXIF orientation once; without a usable tag the same image comes back."""
    try:
        operation = UPRIGHT.get(img.getexif().get(ORIENTATION_TAG, 1))
    except Exception:  # broken metadata must not refuse a readable photo
        return img
    return img if operation is None else img.transpose(operation)


def replace(old: Image.Image, new: Image.Image) -> Image.Image:
    """Return ``new`` and free the pixels of ``old`` now, not at the next garbage collection."""
    if new is not old:
        old.close()
    return new


def decode_upload(
    data: bytes, limits: UploadLimits, content_type: str | None = None
) -> Image.Image:
    """Bytes -> a fresh upright RGB image, or ``UploadError`` (413 too large, 415 type, 422 broken).

    Order matters: size, declared type, real type from the file header, pixel count from the header,
    and only then the full decode. ``content_type=None`` means the caller has no declared type.
    """
    if len(data) > limits.max_bytes:
        raise UploadError(413, f"file larger than {limits.max_bytes / 1e6:.0f} MB")
    if content_type is not None and content_type not in FORMATS:
        raise UploadError(415, "only JPEG and PNG images are accepted")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # own limit below
            img = Image.open(BytesIO(data), formats=list(FORMATS.values()))
        with img:
            if content_type is not None and img.format != FORMATS[content_type]:
                raise UploadError(415, "the file content does not match its declared type")
            if img.width * img.height > limits.max_pixels:
                raise UploadError(
                    413, f"image larger than {limits.max_pixels / 1e6:.0f} megapixels"
                )
            # Pillow needs 4 bytes per pixel: 100 MB for 25 megapixels. Each picture is closed as
            # soon as the next one exists, so at most two are in memory (512 MB host, DEC-018).
            img.load()  # full decode
            picture = replace(img, upright(img))
            if picture.mode != "RGB":
                picture = replace(picture, picture.convert("RGB"))
            clean = Image.new("RGB", picture.size)  # pixels only, no metadata
            clean.paste(picture)
            picture.close()
            return clean
    except Image.DecompressionBombError:
        raise UploadError(413, "image has too many pixels") from None
    except UploadError:
        raise
    except (OSError, SyntaxError, ValueError, EOFError, struct.error):
        raise UploadError(422, "not a readable JPEG or PNG image") from None
