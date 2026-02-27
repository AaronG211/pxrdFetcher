import os
import unittest
from pathlib import Path

from pxrd_types import PipelineSettings
from pxrd_web_pipeline import run_pipeline


class TestPipelineIntegration(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("RUN_PXRD_INTEGRATION") == "1" and bool(os.getenv("OPENAI_API_KEY")),
        "Set RUN_PXRD_INTEGRATION=1 and OPENAI_API_KEY to run integration test",
    )
    def test_end_to_end_single_pdf(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        sample_pdf = project_root / "pdfs" / "10.1002_adfm.201505380.pdf"
        if not sample_pdf.exists():
            self.skipTest(f"Sample PDF not found: {sample_pdf}")

        settings = PipelineSettings(
            model=os.getenv("OPENAI_MODEL", "chatgpt-5.2"),
            batch_limit=1,
            max_pages_per_pdf=2,
            save_debug_boxes=False,
            consensus_passes=1,
            panel_split=True,
        )

        result = run_pipeline([sample_pdf], settings)

        self.assertTrue(Path(result.workspace).exists())
        self.assertTrue(Path(result.workspace, "detected_pages", "detected_pages.csv").exists())
        self.assertTrue(result.zip_path is not None and Path(result.zip_path).exists())
        self.assertIn(result.status, {"completed", "completed_partial", "completed_with_errors", "failed"})


if __name__ == "__main__":
    unittest.main()
