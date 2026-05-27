from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel


class WSRequest(BaseModel):

    type: Literal[
        "text",
        "image",
        "ping",
        "reset"
    ]

    text: Optional[str] = None

    image_base64: Optional[str] = None

    filename: Optional[str] = None