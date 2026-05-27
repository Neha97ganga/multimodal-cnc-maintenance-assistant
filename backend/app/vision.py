from __future__ import annotations

import io

from PIL import Image

from .utils import normalize_whitespace


def ocr_image(
    image_bytes: bytes
) -> str:
    """
    Extract text from CNC panel image
    using OCR.
    """

    try:
        import pytesseract

        image = (
            Image.open(
                io.BytesIO(image_bytes)
            )
            .convert("RGB")
        )

        text = pytesseract.image_to_string(
            image
        )

        return normalize_whitespace(text)

    except Exception:

        return ""