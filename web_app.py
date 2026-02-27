from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_CACHE_DIR = PROJECT_ROOT / ".runs" / "_upload_cache"
ROOT_REQUIREMENTS = PROJECT_ROOT / "requirements.txt"
LEGACY_REQUIREMENTS = PROJECT_ROOT / "discriptions" / "requirements.txt"

REQUIRED_RUNTIME_MODULES = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "fitz": "pymupdf",
    "openai": "openai",
    "matplotlib": "matplotlib",
}


def _missing_runtime_modules() -> list[tuple[str, str]]:
    missing: list[tuple[str, str]] = []
    for module_name, package_name in REQUIRED_RUNTIME_MODULES.items():
        if importlib.util.find_spec(module_name) is None:
            missing.append((module_name, package_name))
    return missing


st.set_page_config(page_title="PXRD Workflow", layout="wide")


_missing = _missing_runtime_modules()
if _missing:
    req_path = ROOT_REQUIREMENTS if ROOT_REQUIREMENTS.exists() else LEGACY_REQUIREMENTS
    missing_modules = ", ".join(mod for mod, _ in _missing)
    missing_packages = " ".join(sorted({pkg for _, pkg in _missing}))
    st.title("PXRD Workflow - Dependency Error")
    st.error(f"Missing Python modules: {missing_modules}")
    st.markdown("Install dependencies with the same Python interpreter running Streamlit:")
    st.code(f"\"{sys.executable}\" -m pip install -r \"{req_path}\"", language="bash")
    st.markdown("Or install only missing packages:")
    st.code(f"\"{sys.executable}\" -m pip install {missing_packages}", language="bash")
    st.info("Recommended launcher: ./start_web_app.sh")
    st.stop()


import pandas as pd

from pxrd_types import PipelineSettings, RunResult
from pxrd_web_pipeline import rerun_digitization_for_item, run_pipeline


if "run_result" not in st.session_state:
    st.session_state.run_result = None
if "pipeline_logs" not in st.session_state:
    st.session_state.pipeline_logs = []


st.title("PXRD Webization and End-to-End Digitization Reconstruction")
st.caption("Upload academic PDF, execute: Detect Pages -> Crop Graphs -> Digitize CSV -> Reconstruct PXRD")


with st.sidebar:
    st.header("Runtime Parameters")
    
    ai_provider = st.radio("AI Provider", ["openai", "gemini"], horizontal=True)
    
    if ai_provider == "openai":
        model = st.text_input("OpenAI model", value=os.getenv("OPENAI_MODEL", "chatgpt-5.2"))
        gemini_model = "gemini-3.1-pro-preview"
    else:
        gemini_model = st.text_input("Gemini model", value=os.getenv("GEMINI_MODEL", "gemini-3.1-pro-preview"))
        model = "chatgpt-5.2"
        
    batch_limit = st.number_input("Batch Limit", min_value=1, max_value=10, value=10, step=1)

    with st.expander("Image & Cropping", expanded=False):
        vision_dpi = st.slider("Vision DPI", min_value=150, max_value=420, value=240, step=10)
        crop_dpi = st.slider("Crop DPI", min_value=300, max_value=800, value=500, step=20)
        consensus_passes = st.slider("Consensus passes", min_value=1, max_value=5, value=3)
        panel_split = st.checkbox("Enable panel split", value=True)
        save_debug_boxes = st.checkbox("Save debug overlays", value=True)

    with st.expander("Digitization Parameters", expanded=False):
        baseline_correction = st.checkbox("Enable baseline correction", value=True)
        savgol_window = st.slider("Savitzky-Golay window", min_value=5, max_value=51, value=17, step=2)
        savgol_polyorder = st.slider("Savitzky-Golay polyorder", min_value=1, max_value=5, value=3)

    with st.expander("Advanced Parameters", expanded=False):
        max_pages_opt = st.number_input("Max pages per PDF (0=all)", min_value=0, max_value=500, value=0, step=1)
        crop_dual_pass = st.checkbox("Crop dual pass", value=True)


def _build_settings() -> PipelineSettings:
    max_pages = None if int(max_pages_opt) <= 0 else int(max_pages_opt)
    return PipelineSettings(
        ai_provider=ai_provider,
        model=model.strip() or "chatgpt-5.2",
        gemini_model=gemini_model.strip() or "gemini-3.1-pro-preview",
        batch_limit=int(batch_limit),
        vision_dpi=int(vision_dpi),
        crop_dpi=int(crop_dpi),
        consensus_passes=int(consensus_passes),
        panel_split=bool(panel_split),
        baseline_correction=bool(baseline_correction),
        savgol_window=int(savgol_window),
        savgol_polyorder=int(savgol_polyorder),
        crop_dual_pass=bool(crop_dual_pass),
        save_debug_boxes=bool(save_debug_boxes),
        max_pages_per_pdf=max_pages,
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip() or None,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip() or None,
    )


def _save_uploaded_files(uploaded_files: list[st.runtime.uploaded_file_manager.UploadedFile]) -> list[Path]:
    UPLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for uf in uploaded_files:
        safe_name = Path(uf.name).name
        out = UPLOAD_CACHE_DIR / safe_name
        if out.exists():
            stem = out.stem
            suffix = out.suffix
            i = 1
            while True:
                candidate = UPLOAD_CACHE_DIR / f"{stem}_{i}{suffix}"
                if not candidate.exists():
                    out = candidate
                    break
                i += 1
        out.write_bytes(uf.getvalue())
        paths.append(out)
    return paths


def _stage_badge(status: str) -> str:
    mapping = {
        "pending": "⚪ pending",
        "running": "🔵 running",
        "success": "🟢 success",
        "partial": "🟡 partial",
        "skipped": "⚫ skipped",
        "failed": "🔴 failed",
    }
    return mapping.get(status, status)


uploader_col, action_col = st.columns([3, 1])
with uploader_col:
    uploaded = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
with action_col:
    run_clicked = st.button("Run Pipeline", use_container_width=True)

progress_placeholder = st.empty()
log_placeholder = st.empty()


if run_clicked:
    st.session_state.pipeline_logs = []
    settings = _build_settings()

    if not uploaded:
        st.error("Please upload at least one PDF first.")
    elif len(uploaded) > settings.batch_limit:
        st.error(f"Uploaded files exceed limit: {settings.batch_limit}")
    elif not settings.openai_api_key:
        st.error("Missing OPENAI_API_KEY (please configure in .env)")
    else:
        input_paths = _save_uploaded_files(uploaded)

        def progress_cb(event: dict) -> None:
            msg = f"[{event.get('stage', 'run')}] {event.get('message', '')}"
            st.session_state.pipeline_logs.append(msg)
            progress_placeholder.info(msg)
            tail = st.session_state.pipeline_logs[-120:]
            log_placeholder.code("\n".join(tail), language="text")

        try:
            result = run_pipeline(input_paths, settings, progress_cb=progress_cb)
            st.session_state.run_result = result
            st.success(f"Run finished: {result.status} ({result.run_id})")
        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")


result: RunResult | None = st.session_state.run_result
if result is not None:
    st.divider()
    st.subheader("Run Results")

    summary_col1, summary_col2, summary_col3 = st.columns(3)
    summary_col1.metric("Run ID", result.run_id)
    summary_col2.metric("Status", result.status)
    summary_col3.metric("PDF count", len(result.pdf_results))

    if result.zip_path and Path(result.zip_path).exists():
        with open(result.zip_path, "rb") as f:
            st.download_button(
                "Download All Artifacts ZIP",
                data=f.read(),
                file_name=Path(result.zip_path).name,
                mime="application/zip",
                use_container_width=True,
            )

    for pdf_result in result.pdf_results:
        with st.expander(f"{pdf_result.pdf_name}", expanded=False):
            stage_df = pd.DataFrame(
                [{k: _stage_badge(v) for k, v in pdf_result.stage_status.items()}]
            ).T.reset_index()
            stage_df.columns = ["stage", "status"]
            st.dataframe(stage_df, use_container_width=True, hide_index=True)

            st.write(f"Detected pages: {pdf_result.detected_pages or []}")
            if pdf_result.graph_pages_pdf and Path(pdf_result.graph_pages_pdf).exists():
                with open(pdf_result.graph_pages_pdf, "rb") as f:
                    st.download_button(
                        "Download graph_pages PDF",
                        data=f.read(),
                        file_name=Path(pdf_result.graph_pages_pdf).name,
                        mime="application/pdf",
                        key=f"dl_graph_pages_{pdf_result.pdf_name}",
                    )

            if pdf_result.crop_manifest and Path(pdf_result.crop_manifest).exists():
                with open(pdf_result.crop_manifest, "r", encoding="utf-8") as f:
                    crop_manifest_payload = json.load(f)

                st.markdown("**Crops & Debug Overlays**")
                for page in crop_manifest_payload.get("pages", []):
                    page_num = int(page.get("page_number_1based", 0))
                    st.markdown(f"Page {page_num}")
                    debug_overlay = page.get("debug_overlay")
                    if debug_overlay and Path(debug_overlay).exists():
                        st.image(str(debug_overlay), caption=f"Page {page_num} debug overlay", use_container_width=True)
                        with open(debug_overlay, "rb") as f:
                            st.download_button(
                                "Download debug overlay",
                                data=f.read(),
                                file_name=Path(debug_overlay).name,
                                mime="image/png",
                                key=f"dl_dbg_{pdf_result.pdf_name}_{page_num}",
                            )

                    crops = page.get("crops", [])
                    if crops:
                        cols = st.columns(3)
                        for idx, crop in enumerate(crops):
                            img_path = Path(crop.get("crop_image", ""))
                            if img_path.exists():
                                with cols[idx % 3]:
                                    st.image(str(img_path), caption=img_path.name, use_container_width=True)
                                    with open(img_path, "rb") as f:
                                        st.download_button(
                                            "Download crop",
                                            data=f.read(),
                                            file_name=img_path.name,
                                            mime="image/png",
                                            key=f"dl_crop_{pdf_result.pdf_name}_{page_num}_{idx}",
                                        )

            st.markdown("**Digitized Data & Replots**")
            for item in pdf_result.digitized_items:
                style_str = f" · style: {item.style}" if getattr(item, 'style', None) else ""
                gap_ratio_str = f" · gap ratio: {item.qc_gap_ratio:.2%}" if getattr(item, 'qc_gap_ratio', None) is not None else ""
                st.markdown(f"`{item.item_id}` · status: **{item.status}**{style_str} · curves: {item.curve_count}{gap_ratio_str}")

                col_a, col_b, col_c = st.columns(3)
                if Path(item.graph_png).exists():
                    col_a.image(item.graph_png, caption="crop", use_container_width=True)
                    with open(item.graph_png, "rb") as f:
                        col_a.download_button(
                            "Download crop",
                            data=f.read(),
                            file_name=Path(item.graph_png).name,
                            mime="image/png",
                            key=f"dl_item_crop_{pdf_result.pdf_name}_{item.item_id}",
                        )
                if item.qa_overlay_path and Path(item.qa_overlay_path).exists():
                    col_b.image(item.qa_overlay_path, caption="qa overlay", use_container_width=True)
                    with open(item.qa_overlay_path, "rb") as f:
                        col_b.download_button(
                            "Download qa overlay",
                            data=f.read(),
                            file_name=Path(item.qa_overlay_path).name,
                            mime="image/png",
                            key=f"dl_item_qa_{pdf_result.pdf_name}_{item.item_id}",
                        )
                if item.replot_paths:
                    for idx, replot_path in enumerate(item.replot_paths):
                        if Path(replot_path).exists():
                            # use dynamic columns if it's beyond the 3rd column
                            display_col = col_c if idx == 0 else st.columns(3)[2]
                            display_col.image(replot_path, caption=f"replot {idx+1}", use_container_width=True)
                            with open(replot_path, "rb") as f:
                                display_col.download_button(
                                    f"Download replot {idx+1}",
                                    data=f.read(),
                                    file_name=Path(replot_path).name,
                                    mime="image/png",
                                    key=f"dl_item_replot_{pdf_result.pdf_name}_{item.item_id}_{idx}",
                                )

                if item.csv_path and Path(item.csv_path).exists():
                    df_preview = pd.read_csv(item.csv_path).head(200)
                    st.dataframe(df_preview, use_container_width=True, hide_index=True)
                    with open(item.csv_path, "rb") as f:
                        st.download_button(
                            "Download CSV",
                            data=f.read(),
                            file_name=Path(item.csv_path).name,
                            mime="text/csv",
                            key=f"dl_csv_{pdf_result.pdf_name}_{item.item_id}",
                        )



            if pdf_result.errors:
                st.error("\n".join(pdf_result.errors))

if st.session_state.pipeline_logs:
    st.divider()
    st.subheader("Run Logs")
    st.code("\n".join(st.session_state.pipeline_logs[-200:]), language="text")
