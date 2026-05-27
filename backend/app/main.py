from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import APP_TITLE, PDF_DIR, TOP_K
from .llm import generate_answer
from .rag import CNCKnowledgeBase
from .schemas import WSRequest
from .utils import decode_base64_image
from .vision import ocr_image

app = FastAPI(title=APP_TITLE)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

kb = CNCKnowledgeBase()


@app.on_event("startup")
async def startup_event() -> None:
    """
    On startup, ingest all PDFs already present in data/pdfs.
    This makes the assistant ready immediately.
    """
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    if kb.is_empty():
        kb.ingest_folder(PDF_DIR)


@app.get("/health")
async def health() -> dict[str, Any]:
    """
    Simple health check for debugging and demo confidence.
    """
    return {
        "ok": True,
        "collection_count": kb.count(),
    }


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)) -> JSONResponse:
    """
    Optional endpoint to upload PDFs into the knowledge base.
    Useful if you want to add manuals without copying them manually.
    """
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []

    for file in files:
        file_path = PDF_DIR / file.filename
        content = await file.read()
        file_path.write_bytes(content)
        saved_files.append(file.filename)

    results = kb.ingest_folder(PDF_DIR)

    return JSONResponse(
        {
            "saved": saved_files,
            "ingested": results,
            "collection_count": kb.count(),
        }
    )


async def stream_answer(ws: WebSocket, answer: str) -> None:
    """
    Send the answer to the frontend in small chunks
    so the UI feels live and responsive.
    """
    words = answer.split()

    if not words:
        await ws.send_json({"type": "partial_answer", "token": ""})
        return

    for word in words:
        await ws.send_json(
            {
                "type": "partial_answer",
                "token": word + " ",
            }
        )
        await asyncio.sleep(0.01)


@app.websocket("/ws/assistant")
async def assistant_socket(ws: WebSocket) -> None:
    """
    Main real-time assistant channel.
    Receives text/image input and returns streamed troubleshooting output.
    """
    await ws.accept()

    try:
        while True:
            raw = await ws.receive_text()
            payload = json.loads(raw)
            req = WSRequest(**payload)

            if req.type == "ping":
                await ws.send_json(
                    {
                        "type": "status",
                        "stage": "pong",
                        "message": "alive",
                    }
                )
                continue

            if req.type == "reset":
                await ws.send_json(
                    {
                        "type": "status",
                        "stage": "reset",
                        "message": "session reset",
                    }
                )
                continue

            user_text = (req.text or "").strip()
            ocr_text = ""

            await ws.send_json(
                {
                    "type": "status",
                    "stage": "received",
                    "message": "input received",
                }
            )

            # If an image is provided, run OCR on it.
            if req.type == "image" and req.image_base64:
                await ws.send_json(
                    {
                        "type": "status",
                        "stage": "ocr",
                        "message": "reading image",
                    }
                )
                image_bytes = decode_base64_image(req.image_base64)
                ocr_text = ocr_image(image_bytes)

                if not user_text:
                    user_text = (
                        "Please explain what I should do based on the CNC image."
                    )

            if not user_text:
                await ws.send_json(
                    {
                        "type": "status",
                        "stage": "error",
                        "message": "empty input",
                    }
                )
                await ws.send_json(
                    {
                        "type": "final_answer",
                        "answer": "Please type a CNC question or upload an image.",
                        "ocr_text": "",
                        "sources": [],
                    }
                )
                continue

            query_for_retrieval = " ".join(
                part for part in [user_text, ocr_text] if part
            ).strip()

            await ws.send_json(
                {
                    "type": "status",
                    "stage": "retrieval",
                    "message": "searching manuals",
                }
            )

            retrieved_items = kb.search(query_for_retrieval, top_k=TOP_K)

            await ws.send_json(
                {
                    "type": "status",
                    "stage": "reasoning",
                    "message": "generating answer",
                }
            )

            answer = generate_answer(
                user_query=user_text,
                ocr_text=ocr_text,
                retrieved_items=retrieved_items,
            )

            await stream_answer(ws, answer)

            await ws.send_json(
                {
                    "type": "final_answer",
                    "answer": answer,
                    "ocr_text": ocr_text,
                    "sources": [
                        {
                            "source": item.source,
                            "page": item.page,
                            "distance": item.distance,
                        }
                        for item in retrieved_items
                    ],
                }
            )

    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await ws.send_json(
                {
                    "type": "status",
                    "stage": "error",
                    "message": str(exc),
                }
            )
        except Exception:
            pass