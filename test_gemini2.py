import base64
from pathlib import Path
from crop_pxrd_graphs import request_graph_boxes_once, render_page_for_vision, GRAPH_BOX_PROMPT
from pxrd_types import PipelineSettings
import fitz
import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

settings = PipelineSettings(
    ai_provider="gemini",
    model="chatgpt-5.2",
    gemini_model="gemini-3.1-pro-preview",
    gemini_api_key=os.getenv("GEMINI_API_KEY"),
)

pdf_path = ".runs/run_20260222_194327_7152778f/detected_pages/graph_pages/10.1002_adfm.201002529_7_graph_pages.pdf"
doc = fitz.open(pdf_path)
image_b64, _ = render_page_for_vision(doc[0], dpi=240)

client = genai.Client(api_key=settings.gemini_api_key)
image_bytes = base64.b64decode(image_b64)
resp = client.models.generate_content(
    model=settings.gemini_model,
    contents=[
        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
        GRAPH_BOX_PROMPT
    ],
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.0
    )
)
print("RAW TEXT:")
print(resp.text)
