
import os
import re

from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


# -----------------------------
# 1. Configuration
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing from .env")

client = Groq(api_key=api_key)

app = FastAPI(title="Research Paper Humanizer")

MAX_WORDS = 25000
CHUNK_WORDS = 1200

MODEL = "openai/gpt-oss-120b"


# -----------------------------
# 2. Request Model
# -----------------------------

class PaperRequest(BaseModel):
    text: str = Field(min_length=1)
    style: str = "Natural academic"


# -----------------------------
# 3. Split Text into Chunks
# -----------------------------

def split_into_chunks(text, max_words=CHUNK_WORDS):

    paragraphs = re.split(r"\n\s*\n", text.strip())

    chunks = []
    current_chunk = []
    current_count = 0

    for paragraph in paragraphs:

        words = paragraph.split()

        if not words:
            continue

        # Handle very large paragraphs
        if len(words) > max_words:

            if current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = []
                current_count = 0

            for i in range(0, len(words), max_words):
                chunks.append(
                    " ".join(words[i:i + max_words])
                )

            continue

        # Start a new chunk when the limit is reached
        if current_count + len(words) > max_words:

            chunks.append("\n\n".join(current_chunk))

            current_chunk = []
            current_count = 0

        current_chunk.append(paragraph)
        current_count += len(words)

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


# -----------------------------
# 4. Improve Academic Writing
# -----------------------------

def improve_text(chunk, style, chunk_number, total_chunks):

    prompt = f"""
You are an academic writing improvement assistant.

Improve the following research paper passage.

Writing style: {style}

Instructions:

1. Improve grammar, clarity and sentence flow.
2. Use natural, fluent academic English.
3. Preserve the original meaning and factual claims.
4. Do not invent information, statistics or references.
5. Preserve technical terminology.
6. Preserve citations, equations and reference markers.
7. Keep paragraph structure wherever possible.
8. Do not remove important information.
9. Do not add unnecessary introductions or conclusions.
10. Return only the improved passage.

This is chunk {chunk_number} of {total_chunks}.
Treat it as part of a larger research paper.

PASSAGE:

{chunk}
"""

    response = client.chat.completions.create(

        model=MODEL,

        messages=[
            {
                "role": "system",
                "content": (
                    "You improve academic writing while preserving "
                    "the author's meaning and factual content."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.2
    )

    result = response.choices[0].message.content

    if not result:
        raise ValueError("AI returned an empty response")

    return result.strip()


# -----------------------------
# 5. Home Route
# -----------------------------

@app.get("/")
def home():

    return FileResponse(BASE_DIR / "index.html")


# -----------------------------
# 6. Humanize Research Paper
# -----------------------------

@app.post("/humanize")
def humanize_paper(request: PaperRequest):

    text = request.text.strip()

    word_count = len(text.split())

    if word_count == 0:
        raise HTTPException(
            status_code=400,
            detail="Please enter some text."
        )

    if word_count > MAX_WORDS:
        raise HTTPException(
            status_code=400,
            detail="Maximum limit is 25,000 words."
        )

    allowed_styles = [
        "Natural academic",
        "Simple academic",
        "Formal research"
    ]

    if request.style not in allowed_styles:
        raise HTTPException(
            status_code=400,
            detail="Invalid writing style."
        )

    chunks = split_into_chunks(text)

    improved_chunks = []

    for index, chunk in enumerate(chunks, start=1):

        try:

            result = improve_text(
                chunk,
                request.style,
                index,
                len(chunks)
            )

            improved_chunks.append(result)

        except Exception as e:

            raise HTTPException(
                status_code=502,
                detail=(
                    f"Failed processing chunk {index}: {str(e)}"
                )
            )

    final_text = "\n\n".join(improved_chunks)

    return {
        "success": True,
        "original_words": word_count,
        "processed_chunks": len(chunks),
        "improved_text": final_text
    }
