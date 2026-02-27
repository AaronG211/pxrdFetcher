import base64
from pathlib import Path
from crop_pxrd_graphs import request_graph_boxes, render_page_for_vision, GRAPH_BOX_PROMPT
from pxrd_types import PipelineSettings
import fitz
import os
from dotenv import load_dotenv

load_dotenv()

settings = PipelineSettings(
    ai_provider="gemini",
    model="chatgpt-5.2",
    gemini_model="gemini-3.1-pro-preview",
    batch_limit=10,
    vision_dpi=240,
    crop_dpi=500,
    consensus_passes=1,
    panel_split=False,
    baseline_correction=False,
    savgol_window=17,
    savgol_polyorder=3,
    crop_dual_pass=False,
    save_debug_boxes=False,
    max_pages_per_pdf=None,
    openai_api_key=os.getenv("OPENAI_API_KEY", "dummy"),
    gemini_api_key=os.getenv("GEMINI_API_KEY", "dummy"),
)

pdf_path = ".runs/run_20260222_194327_7152778f/detected_pages/graph_pages/10.1002_adfm.201002529_7_graph_pages.pdf"
doc = fitz.open(pdf_path)
image_b64, _ = render_page_for_vision(doc[0], dpi=240)
try:
    res = request_graph_boxes(
        settings=settings,
        image_b64=image_b64,
        min_area_ratio=0.008,
        max_area_ratio=0.98,
        max_graphs_per_page=28,
    )
    print("Boxes:", res)
except Exception as e:
    print("Exception:", e)
