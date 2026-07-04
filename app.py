"""
Adhyan Projects -- AI Resume Reviewer (single-file version)

One Python file. Run it, open a browser, done.

Setup:
    pip install fastapi uvicorn python-multipart pdfplumber python-docx groq python-dotenv

Run:
    python app.py

Then open http://localhost:8000 in your browser.

Before running, set your Groq API key (free, no card) from https://console.groq.com/keys
either as an environment variable:
    export GROQ_API_KEY=gsk_your_key_here      (Mac/Linux)
    set GROQ_API_KEY=gsk_your_key_here          (Windows)
or by creating a file named ".env" next to this script containing:
    GROQ_API_KEY=gsk_your_key_here
"""

import io
import json
import logging
import os
import re

from dotenv import load_dotenv
load_dotenv()  # reads .env if present, harmless if it isn't

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn
import pdfplumber
from docx import Document
from groq import Groq, APIError, APIConnectionError, APIStatusError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("adhyan")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5MB

app = FastAPI(title="Adhyan Projects -- AI Resume Reviewer (single file)")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            text = "\n".join((page.extract_text() or "") for page in pdf.pages).strip()
    except Exception as exc:
        raise HTTPException(422, "Couldn't read that PDF. It may be scanned/image-based or corrupted.") from exc
    if not text:
        raise HTTPException(422, "No readable text found in that PDF. It looks like a scanned image.")
    return text


def extract_text_from_docx(file_bytes: bytes) -> str:
    try:
        doc = Document(io.BytesIO(file_bytes))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        text = "\n".join(parts).strip()
    except Exception as exc:
        raise HTTPException(422, "Couldn't read that DOCX file. It may be corrupted.") from exc
    if not text:
        raise HTTPException(422, "No readable text found in that document.")
    return text


# ---------------------------------------------------------------------------
# Review engine (Groq)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a meticulous resume reviewer for "Adhyan Projects". You analyze resumes \
the way a hiring manager AND an ATS parser both would: exacting, specific, and unwilling to hand \
out vague praise.

Rules:
- Be concrete. Never say "add more action verbs" without the exact verb and exact sentence.
- Every "flag" finding must reference an exact phrase from the resume, with a rewrite_example \
containing real, usable text where a rewrite would help.
- Every "clear" finding must be genuinely earned.
- Sub-scores must be genuinely differentiated, not all the same number.
- Tone: direct, plain, respectful. No corporate filler, no exclamation marks.

Respond with ONLY valid JSON, no markdown fences, no commentary, matching exactly:
{
  "overall_score": <int 0-100>,
  "headline": "<one direct sentence>",
  "sub_scores": [
    {"label": "ATS Fit", "score": <int>, "summary": "<one sentence>"},
    {"label": "Impact & Quantification", "score": <int>, "summary": "<one sentence>"},
    {"label": "Clarity", "score": <int>, "summary": "<one sentence>"},
    {"label": "Formatting", "score": <int>, "summary": "<one sentence>"},
    {"label": "Keyword Relevance", "score": <int>, "summary": "<one sentence>"}
  ],
  "findings": [
    {"verdict": "flag" | "clear", "section": "<section name>", "note": "<specific observation>",
     "rewrite_example": "<concrete rewrite text, or null>"}
  ],
  "target_role": "<role if provided, else null>"
}
Produce 6-12 findings, ordered by importance. Exactly 5 sub_scores in the order shown."""


def extract_json(raw: str) -> dict:
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        first, last = raw.find("{"), raw.rfind("}")
        if first != -1 and last > first:
            return json.loads(raw[first:last + 1])
        raise


def call_groq(client: Groq, model: str, resume_text: str, target_role: str | None) -> str:
    role_line = f"\nTarget role: {target_role}\n" if target_role else ""
    completion = client.chat.completions.create(
        model=model,
        max_tokens=3000,
        temperature=0.4,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Review this resume.{role_line}\n---\n{resume_text}\n---"},
        ],
    )
    return completion.choices[0].message.content or ""


def run_review(resume_text: str, target_role: str | None) -> dict:
    if not GROQ_API_KEY:
        raise HTTPException(500, "Server is missing GROQ_API_KEY. Set it as an env var or in a .env file.")

    client = Groq(api_key=GROQ_API_KEY)
    candidates = [GROQ_MODEL, "llama-3.1-8b-instant", "gemma2-9b-it"]
    candidates = list(dict.fromkeys(candidates))  # de-dupe, keep order

    last_error = None
    raw_text = ""
    used_model = None

    for model in candidates:
        try:
            raw_text = call_groq(client, model, resume_text, target_role)
            used_model = model
            break
        except APIStatusError as exc:
            logger.warning("Model '%s' failed (%s): %s", model, exc.status_code, exc.message)
            last_error = exc
            if exc.status_code not in (404, 400):
                break
        except APIConnectionError as exc:
            logger.error("Could not reach Groq: %s", exc)
            last_error = exc
            break
        except APIError as exc:
            logger.error("Groq API error: %s", exc)
            last_error = exc
            break

    if used_model is None:
        detail = "The review service is temporarily unavailable."
        if isinstance(last_error, APIStatusError):
            if last_error.status_code == 401:
                detail = "Your Groq API key is invalid. Check GROQ_API_KEY."
            elif last_error.status_code == 429:
                detail = "Groq's free-tier rate limit was hit. Wait a minute and try again."
            elif last_error.status_code in (404, 400):
                detail = "No configured Groq model is available right now."
            else:
                detail = f"Groq API error (status {last_error.status_code}): {last_error.message}"
        elif isinstance(last_error, APIConnectionError):
            detail = "Couldn't reach Groq's API -- check your internet connection."
        logger.error("All model attempts failed: %s", last_error)
        raise HTTPException(502, detail)

    try:
        return extract_json(raw_text)
    except Exception:
        logger.warning("Bad JSON from model, retrying once. Raw: %s", raw_text[:500])
        try:
            raw_retry = call_groq(client, used_model, resume_text, target_role)
            return extract_json(raw_retry)
        except Exception as exc:
            logger.error("Retry also failed: %s", exc)
            raise HTTPException(502, "The review service returned an unreadable response. Try again.") from exc


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(os.path.dirname(__file__), "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/review")
async def review(file: UploadFile = File(...), target_role: str | None = Form(default=None)):
    if not file.filename:
        raise HTTPException(422, "No file provided.")

    ext = os.path.splitext(file.filename.lower())[1]
    if ext not in (".pdf", ".docx"):
        raise HTTPException(422, f"Unsupported file type '{ext}'. Upload a PDF or DOCX.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(422, "The uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is too large. Max size is 5MB.")

    logger.info("Reviewing %s (%d bytes)", file.filename, len(file_bytes))

    text = extract_text_from_pdf(file_bytes) if ext == ".pdf" else extract_text_from_docx(file_bytes)
    text = text[:20000]  # cap absurdly long resumes

    cleaned_role = target_role.strip() if target_role and target_role.strip() else None
    review_data = run_review(text, cleaned_role)

    logger.info("Review complete: overall_score=%s", review_data.get("overall_score"))

    return JSONResponse({
        "filename": file.filename,
        "extension": ext,
        "review": review_data,
    })


if __name__ == "__main__":
    if not GROQ_API_KEY:
        print("\n  WARNING: GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys")
        print("  Set it with:  export GROQ_API_KEY=gsk_your_key_here   (then rerun this script)\n")
    print("  Starting server -- open http://localhost:8000 in your browser\n")
    uvicorn.run(app, host="127.0.0.1", port=8000)
