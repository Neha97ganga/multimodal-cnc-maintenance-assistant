from __future__ import annotations

import asyncio
import base64
import json
import os
from typing import Any

import streamlit as st
import websockets

BACKEND_WS_URL = os.getenv(
    "BACKEND_WS_URL",
    "ws://localhost:8000/ws/assistant",
)

st.set_page_config(
    page_title="Carbyn CNC Assistant",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp {
            background: #ffffff;
        }

        /* Hide Streamlit chrome */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header { visibility: hidden; }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 8rem;
            max-width: 1100px;
        }

        .chat-title {
            font-size: 1.8rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }

        .chat-subtitle {
            color: #6b7280;
            margin-bottom: 1.25rem;
        }

        .fixed-input-wrap {
            position: fixed;
            left: 50%;
            transform: translateX(-50%);
            bottom: 18px;
            width: min(920px, calc(100vw - 32px));
            z-index: 9999;
            background: white;
            border: 1px solid #e5e7eb;
            border-radius: 28px;
            box-shadow: 0 8px 30px rgba(0,0,0,0.08);
            padding: 12px 14px 10px 14px;
        }

        .input-toolbar {
            display: flex;
            gap: 10px;
            align-items: center;
            margin-top: 10px;
            flex-wrap: wrap;
        }

        .tool-hint {
            font-size: 0.85rem;
            color: #6b7280;
            margin-top: 0.35rem;
        }

        .stChatMessage {
            border-radius: 18px;
        }

        .compact-upload label {
            font-size: 0.92rem !important;
        }

        /* Make the bottom chat input look more compact */
        div[data-testid="stChatInput"] {
            background: white;
        }

        div[data-testid="stChatInput"] textarea {
            border-radius: 22px !important;
            border: 1px solid #d1d5db !important;
            padding: 0.9rem 1rem !important;
            min-height: 54px !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="chat-title">🛠️ Carbyn CNC Real-Time Maintenance Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="chat-subtitle">Voice, image, and grounded CNC troubleshooting over FastAPI + WebSocket + RAG</div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_image" not in st.session_state:
    st.session_state.pending_image = None

if "pending_image_name" not in st.session_state:
    st.session_state.pending_image_name = None

if "last_ocr_text" not in st.session_state:
    st.session_state.last_ocr_text = ""

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []


def image_to_data_url(uploaded_file) -> str:
    image_bytes = uploaded_file.read()
    mime_type = uploaded_file.type or "image/png"
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


async def stream_assistant_response(
    payload: dict[str, Any],
    ws_url: str,
):
    status_box = st.empty()
    answer_box = st.empty()
    ocr_box = st.empty()
    sources_box = st.empty()

    streamed_text = ""
    final_message: dict[str, Any] = {}

    async with websockets.connect(ws_url, max_size=20 * 1024 * 1024) as ws:
        await ws.send(json.dumps(payload))

        while True:
            raw = await ws.recv()
            msg = json.loads(raw)

            if msg.get("type") == "status":
                stage = msg.get("stage", "status")
                message = msg.get("message", "")
                status_box.info(f"{stage}: {message}")

            elif msg.get("type") == "partial_answer":
                streamed_text += msg.get("token", "")
                answer_box.markdown(streamed_text)

            elif msg.get("type") == "final_answer":
                final_message = msg
                answer = msg.get("answer", streamed_text) or streamed_text
                answer_box.markdown(answer)

                ocr_text = msg.get("ocr_text", "").strip()
                if ocr_text:
                    ocr_box.subheader("OCR extracted from image")
                    ocr_box.code(ocr_text)

                sources = msg.get("sources", [])
                if sources:
                    sources_box.subheader("Retrieved sources")
                    for i, src in enumerate(sources, start=1):
                        source_name = src.get("source", "unknown")
                        page = src.get("page", None)
                        distance = src.get("distance", None)
                        line = f"{i}. {source_name}"
                        if page is not None:
                            line += f" | page {page}"
                        if isinstance(distance, (int, float)):
                            line += f" | distance {distance:.3f}"
                        sources_box.write(line)

                break

    return final_message


# Main chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user" and msg.get("image") is not None:
            st.markdown(msg["content"])
            st.image(msg["image"], use_container_width=True)
        else:
            st.markdown(msg["content"])

# Compact upload area near the bottom, like a lightweight assistant tool row
st.markdown("---")
upload_col, hint_col = st.columns([1.2, 2.8])
with upload_col:
    uploaded_image = st.file_uploader(
        "Upload image",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed",
        key="cnc_image_upload",
    )
with hint_col:
    st.markdown(
        '<div class="tool-hint">Attach a CNC panel photo or alarm screen. Then type your question below.</div>',
        unsafe_allow_html=True,
    )

if uploaded_image is not None:
    st.session_state.pending_image = image_to_data_url(uploaded_image)
    st.session_state.pending_image_name = uploaded_image.name
    st.image(uploaded_image, caption="Attached image", use_container_width=True)

prompt = st.chat_input("Ask anything")

if prompt:
    payload: dict[str, Any] = {
        "type": "image" if st.session_state.pending_image is not None else "text",
        "text": prompt.strip(),
        "session_id": "streamlit-session",
    }

    user_message: dict[str, Any] = {
        "role": "user",
        "content": prompt.strip(),
    }

    if st.session_state.pending_image is not None:
        payload["image_base64"] = st.session_state.pending_image
        payload["filename"] = st.session_state.pending_image_name or "cnc_image.png"
        user_message["image"] = uploaded_image

    st.session_state.messages.append(user_message)

    with st.chat_message("user"):
        st.markdown(prompt.strip())
        if st.session_state.pending_image is not None and uploaded_image is not None:
            st.image(uploaded_image, use_container_width=True)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing CNC manuals and generating response..."):
            try:
                result = asyncio.run(stream_assistant_response(payload, BACKEND_WS_URL))
                answer = result.get("answer", "") if isinstance(result, dict) else ""
                ocr_text = result.get("ocr_text", "") if isinstance(result, dict) else ""
                sources = result.get("sources", []) if isinstance(result, dict) else []

                st.session_state.last_ocr_text = ocr_text
                st.session_state.last_sources = sources

                if answer:
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                        }
                    )
            except Exception as exc:
                st.error(f"Failed to connect to backend: {exc}")
                error_msg = f"Connection error: {exc}"
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_msg,
                    }
                )

    # Clear pending image after send so next question starts fresh
    st.session_state.pending_image = None
    st.session_state.pending_image_name = None
    st.rerun()