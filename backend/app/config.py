from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_DIR = DATA_DIR / "chroma"

APP_TITLE = "Carbyn CNC Assistant"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
).strip()

CHROMA_COLLECTION = "cnc_manuals"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

TOP_K = 3

CHUNK_SIZE_WORDS = 180
CHUNK_OVERLAP_WORDS = 50