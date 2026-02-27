#!/usr/bin/env python3
"""
Initialize pagesWithGraphs.csv with one row per PDF in pdfs/, then detect PXRD
graphs per page via OpenAI Vision API and update the pages column.
"""

import base64
import csv
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fitz  # pymupdf
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
PDF_DIR = PROJECT_ROOT / "pdfs"
GRAPHS_DIR = PROJECT_ROOT / "graphs"
CSV_PATH = PROJECT_ROOT / "pagesWithGraphs.csv"
API_DELAY_SEC = 0
MAX_CONCURRENT_PAGES = int(os.getenv("PXRD_MAX_WORKERS", "10"))

PXRD_PROMPT = """Analyze this image. Does it contain a PXRD (powder X-ray diffraction) pattern or graph?
Return ONLY JSON with this schema:
{
  "is_pxrd": true,
  "style": "single|stacked|rietveld|mixed",
  "num_traces_est": 1,
  "x_quantity_hint": "two_theta|d_spacing|q|unknown",
  "y_scale_hint": "linear|log|unknown"
}
Rules:
- is_pxrd is a boolean indicating if it's a PXRD graph.
- style indicates if there is a single curve, multiple stacked curves, a rietveld refinement (often with points, lines, and difference curves), or mixed.
- num_traces_est is an integer estimation of the number of curves.
- x_quantity_hint what the x axis represents.
- y_scale_hint what the y axis scale is.
"""

def get_pdfs() -> list[Path]:
    """Return sorted list of .pdf paths under pdfs/ (relative to project root)."""
    if not PDF_DIR.is_dir():
        return []
    paths = []
    for p in PDF_DIR.iterdir():
        if p.suffix.lower() == ".pdf":
            paths.append(Path("pdfs") / p.name)
    return sorted(paths)


def read_csv() -> dict[str, str]:
    """Read CSV into dict: pdf path -> pages string."""
    out = {}
    if not CSV_PATH.exists():
        return out
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if r.fieldnames != ["pdf", "pages"]:
            return out
        for row in r:
            out[row["pdf"]] = row["pages"]
    return out


def write_csv(rows: list[tuple[str, str]]) -> None:
    """Write full CSV from list of (pdf, pages)."""
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pdf", "pages"])
        w.writerows(rows)


def ensure_csv_initialized() -> dict[str, str]:
    """Ensure every PDF in pdfs/ has a row with pages=-1; return current state."""
    pdfs = get_pdfs()
    state = read_csv()
    for pdf_key in pdfs:
        pdf_str = str(pdf_key)
        if pdf_str not in state:
            state[pdf_str] = "-1"
    rows = [(str(p), state[str(p)]) for p in sorted(pdfs, key=str)]
    write_csv(rows)
    return state


def page_to_png_base64(doc: fitz.Document, page_no: int) -> str:
    """Render one page to PNG and return base64 string."""
    page = doc[page_no]
    pix = page.get_pixmap(dpi=150, alpha=False)
    png_bytes = pix.tobytes("png")
    return base64.b64encode(png_bytes).decode("ascii")


def _extract_json_object(text: str) -> dict:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    if not cleaned.startswith("{"):
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return {}
        cleaned = match.group(0)
    import json
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}

from pxrd_types import PipelineSettings
from google import genai
from google.genai import types

def has_pxrd_with_retry(settings: PipelineSettings, image_b64: str, retries: int = 2) -> dict:
    """ Ask vision model if image contains PXRD; return JSON payload. """
    for attempt in range(retries + 1):
        try:
            if settings.ai_provider == "gemini":
                client = genai.Client(api_key=settings.gemini_api_key)
                image_bytes = base64.b64decode(image_b64)
                
                resp = client.models.generate_content(
                    model=settings.gemini_model,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                        PXRD_PROMPT
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0
                    )
                )
                text = resp.text
            else:
                client = OpenAI(api_key=settings.openai_api_key)
                content = [
                    {"type": "text", "text": PXRD_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                ]
                resp = client.chat.completions.create(
                    model=settings.model,
                    messages=[{"role": "user", "content": content}],
                    response_format={"type": "json_object"},
                    max_completion_tokens=500,
                    temperature=0.0
                )
                if not resp.choices:
                    return {"is_pxrd": False}
                text = resp.choices[0].message.content or ""
                
            payload = _extract_json_object(text)
            return payload
        except Exception as e:
            print(f"  API error (attempt {attempt}): {e}")
            import traceback
            with open("gemini_api_error.log", "a") as f:
                f.write(f"Error on attempt {attempt}:\n")
                traceback.print_exc(file=f)
            if attempt >= retries:
                raise RuntimeError(f"Vision API failed after {retries} retries: {e}") from e
    raise RuntimeError("Vision API failed")

