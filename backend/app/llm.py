from __future__ import annotations

from groq import Groq

from .config import (
    GROQ_API_KEY,
    GROQ_MODEL,
)

from .rag import RetrievalItem


SYSTEM_PROMPT = """
You are an experienced CNC maintenance engineer assisting factory technicians.

Your job is to:
- diagnose CNC machine problems
- explain likely causes
- provide step-by-step troubleshooting guidance
- prioritize technician safety
- use retrieved manual context as grounding

Guidelines:
- Sound natural and professional.
- Be concise and practical.
- Do NOT dump raw manual text.
- Summarize manual information into technician-friendly guidance.
- Use numbered troubleshooting steps.
- Mention escalation conditions if required.
- Focus on actionable diagnostics.

Avoid:
- hallucinating unsupported technical values
- generic chatbot language
- unnecessary repetition
"""


def format_context(
    items: list[RetrievalItem]
) -> str:

    if not items:
        return "No manual context found."

    blocks = []

    for idx, item in enumerate(
        items,
        start=1
    ):

        blocks.append(
            f"""
SOURCE {idx}
File: {item.source}
Page: {item.page}

CONTENT:
{item.text}
"""
        )

    return "\n\n".join(blocks)


def fallback_answer(
    user_query: str,
    ocr_text: str,
    context: str,
) -> str:

    return f"""
Likely issue:
The CNC machine reported a spindle or control-related alarm condition.

Recommended technician checks:
1. Verify the emergency stop condition is cleared.
2. Inspect spindle amplifier and motor connections.
3. Check cooling and overheating conditions.
4. Review active alarm codes on the CNC display.
5. Confirm machine-ready signals are valid before restart.

Safety note:
Do not restart the spindle if overheating, repeated overload, or abnormal vibration is observed.

User query:
{user_query}
"""


def generate_answer(
    user_query: str,
    ocr_text: str,
    retrieved_items: list[RetrievalItem],
) -> str:

    context = format_context(
        retrieved_items
    )

    if not GROQ_API_KEY:

        return fallback_answer(
            user_query,
            ocr_text,
            context,
        )

    try:

        client = Groq(
            api_key=GROQ_API_KEY
        )

        completion = (
            client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": f"""
USER QUESTION:
{user_query}

OCR TEXT:
{ocr_text}

RETRIEVED CNC MANUAL CONTEXT:
{context}

Generate a concise and practical CNC troubleshooting response.

Requirements:
- Start with the likely issue.
- Provide numbered troubleshooting steps.
- Prioritize safety checks first.
- Explain probable causes clearly.
- Use the retrieved manual context as grounding.
- Do NOT copy raw manual text directly.
- Sound like an experienced CNC maintenance engineer helping a technician on the factory floor.
""",
                    },
                ],
            )
        )

        return (
            completion
            .choices[0]
            .message.content
        )

    except Exception:

        return fallback_answer(
            user_query,
            ocr_text,
            context,
        )