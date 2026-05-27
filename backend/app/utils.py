from __future__ import annotations

import base64


def decode_base64_image(data: str) -> bytes:
    """
    Converts base64 image string into bytes.
    """

    if "," in data and data.startswith("data:"):
        data = data.split(",", 1)[1]

    return base64.b64decode(data)


def normalize_whitespace(text: str) -> str:
    """
    Removes extra spaces/newlines.
    """

    return " ".join(text.split()).strip()


def chunk_words(
    text: str,
    chunk_size: int = 250,
    overlap: int = 50
) -> list[str]:

    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):

        end = min(len(words), start + chunk_size)

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks