# Carbyn CNC Real-Time Maintenance Assistant

A real-time AI assistant for hands-free CNC maintenance troubleshooting.

## What it does
- Accepts text and image input
- Reads CNC panel photos using OCR
- Retrieves relevant chunks from CNC manuals using RAG
- Generates step-by-step troubleshooting guidance
- Streams the answer in real time through WebSockets
- Uses Streamlit for the user interface and FastAPI for the backend

## Project structure

carbyn_cnc_assistant/
├── backend/
│   └── app/
│       ├── main.py
│       ├── rag.py
│       ├── llm.py
│       ├── vision.py
│       ├── config.py
│       ├── schemas.py
│       └── utils.py
├── frontend/
│   └── streamlit_app.py
├── data/
│   ├── pdfs/
│   └── chroma/
├── requirements.txt
├── .env
└── README.md

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt