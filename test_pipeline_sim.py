import os
from pathlib import Path
from pxrd_types import PipelineSettings
from dotenv import load_dotenv

load_dotenv()

settings = PipelineSettings(
    ai_provider="gemini",
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    gemini_api_key=os.getenv("GEMINI_API_KEY"),
    gemini_model="gemini-3.1-pro-preview",
    batch_limit=10,
    vision_dpi=150,
    crop_dpi=500,
    consensus_passes=3,
    panel_split=True,
    baseline_correction=True,
    savgol_window=17,
    savgol_polyorder=3,
    save_debug_boxes=True,
    crop_dual_pass=True,
    max_pages_per_pdf=None
)

from pxrd_web_pipeline import run_pipeline

pdf_path = Path("pdfs/10.1002_adfm.201002529.pdf")
print("Running pipeline simulation...")
try:
    def cb(event):
        print("Progress:", event.get("stage"), event.get("message"))
    result = run_pipeline([pdf_path], settings, progress_cb=cb)
    print("Pipeline result:", result.status)
except Exception as e:
    import traceback
    traceback.print_exc()
