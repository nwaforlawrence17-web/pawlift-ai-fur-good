"""Strict upload and image validation utilities (zero HTTP 500 crashes)."""

from __future__ import annotations

from io import BytesIO

import imagehash
from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps, UnidentifiedImageError

# Guard against decompression bombs while keeping valid photos well within RAM limits.
Image.MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_MIME_BY_MAGIC = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
}


def detect_image_format_by_magic(raw_bytes: bytes) -> str | None:
    """Inspect magic bytes to identify JPEG, PNG, or WEBP regardless of filename."""
    if len(raw_bytes) < 12:
        return None
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "webp"
    return None


async def read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in chunks and reject payloads exceeding max_bytes with 422."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 256 * 1024

    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Image upload exceeds maximum allowed size of "
                    f"{max_bytes // (1024 * 1024)} MB."
                ),
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded image file is empty.",
        )
    return raw_bytes


def validate_and_decode_image(raw_bytes: bytes) -> tuple[Image.Image, str, str]:
    """Verify magic bytes, decode safely via Pillow, and return (RGB Image, mime, phash)."""
    detected = detect_image_format_by_magic(raw_bytes)
    if detected is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Unsupported or invalid image file. Allowed formats: JPEG, PNG, WEBP.",
        )

    try:
        with Image.open(BytesIO(raw_bytes)) as decoded:
            decoded.load()
            transposed = ImageOps.exif_transpose(decoded)
            rgb_image = transposed.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Corrupt or unreadable image payload: {type(exc).__name__}",
        ) from exc

    phash_hex = str(imagehash.phash(rgb_image))
    return rgb_image, ALLOWED_MIME_BY_MAGIC[detected], phash_hex
