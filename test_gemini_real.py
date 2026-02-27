import os
from pathlib import Path
import fitz
from pxrd_types import PipelineSettings
from dotenv import load_dotenv
from detect_pxrd import has_pxrd_with_retry, page_to_png_base64

load_dotenv()

settings = PipelineSettings(
    ai_provider="gemini",
    gemini_api_key=os.getenv("GEMINI_API_KEY"),
    gemini_model="gemini-3.1-pro-preview"
)

pdf_path = Path("pdfs/10.1002_adfm.201002529.pdf")
print(f"Testing Gemini Vision on {pdf_path}")

try:
    with fitz.open(pdf_path) as doc:
        # Test just page 4 (index 3) because user's screenshot shows 10.1002_adfm.201002529_4.pdf
        # We will test page index 3 (page 4)
        for page_idx in range(min(5, len(doc))):
            print(f"--- Page {page_idx + 1} ---")
            image_b64 = page_to_png_base64(doc, page_idx)
            result = has_pxrd_with_retry(settings, image_b64, retries=0)
            print(f"Result for page {page_idx + 1}: {result}")
except Exception as e:
    import traceback
    traceback.print_exc()
