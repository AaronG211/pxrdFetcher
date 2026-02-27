from __future__ import annotations

import base64
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import fitz  # pymupdf
from openai import OpenAI

import crop_pxrd_graphs
import detect_pxrd
from digitize_pxrd import digitize_graph_image
from pxrd_io import (
    build_artifacts_zip,
    copy_input_files,
    create_run_workspace,
    get_run_path,
    iter_graph_crop_pairs,
    save_run_manifest,
    write_detected_pages_csv,
)
from pxrd_types import DigitizedItem, PdfResult, PipelineSettings, RunResult

ProgressCB = Callable[[dict[str, Any]], None]


def _emit(progress_cb: ProgressCB | None, stage: str, message: str, **extra: Any) -> None:
    if progress_cb is None:
        return
    payload = {"stage": stage, "message": message}
    payload.update(extra)
    progress_cb(payload)


def _has_pxrd_with_retry(client: OpenAI, model: str, image_b64: str, retries: int = 2) -> dict[str, Any]:
    content = [
        {"type": "text", "text": detect_pxrd.PXRD_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
    ]

    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                response_format={"type": "json_object"},
                max_completion_tokens=500,
            )
            if not resp.choices:
                return {"is_pxrd": False}
            text = resp.choices[0].message.content or ""
            payload = detect_pxrd._extract_json_object(text)
            return payload
        except Exception:
            if attempt >= retries:
                return {"is_pxrd": False}
    return {"is_pxrd": False}


def _detect_pages_for_pdf(
    pdf_path: Path,
    settings: PipelineSettings,
    progress_cb: ProgressCB | None,
) -> tuple[list[int], dict[int, dict]]:
    pages_with_pxrd: list[int] = []
    page_metadata: dict[int, dict] = {}
    with fitz.open(pdf_path) as doc:
        n_pages = len(doc)
        if settings.max_pages_per_pdf is not None and settings.max_pages_per_pdf > 0:
            n_pages = min(n_pages, settings.max_pages_per_pdf)

        for page_idx in range(n_pages):
            image_b64 = detect_pxrd.page_to_png_base64(doc, page_idx)
            payload = detect_pxrd.has_pxrd_with_retry(settings, image_b64, retries=2)
            has_pxrd = bool(payload.get("is_pxrd", False))
            if has_pxrd:
                pages_with_pxrd.append(page_idx + 1)
                page_metadata[page_idx + 1] = payload
            _emit(
                progress_cb,
                stage="stage1_detect_pages",
                message=f"{pdf_path.name} page {page_idx + 1}/{n_pages}",
                pdf_name=pdf_path.name,
                page=page_idx + 1,
                total_pages=n_pages,
                has_pxrd=has_pxrd,
            )

    return pages_with_pxrd, page_metadata


def _export_graph_pages_pdf(source_pdf: Path, page_numbers_1based: list[int], out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open(source_pdf) as src:
        with fitz.open() as dst:
            for page_num in page_numbers_1based:
                idx = page_num - 1
                if 0 <= idx < len(src):
                    dst.insert_pdf(src, from_page=idx, to_page=idx)
            if len(dst) > 0:
                dst.save(out_pdf)


def _update_pdf_stage_status(pdf_result: PdfResult) -> None:
    if not pdf_result.detected_pages:
        pdf_result.stage_status["stage2_crop_graphs"] = "skipped"
        pdf_result.stage_status["stage3_redigitalize"] = "skipped"
        pdf_result.stage_status["stage4_replot"] = "skipped"
        return

    if pdf_result.stage_status["stage2_crop_graphs"] == "failed":
        pdf_result.stage_status["stage3_redigitalize"] = "skipped"
        pdf_result.stage_status["stage4_replot"] = "skipped"
        return

    if not pdf_result.digitized_items:
        if pdf_result.stage_status["stage2_crop_graphs"] == "success":
            pdf_result.stage_status["stage3_redigitalize"] = "failed"
            pdf_result.stage_status["stage4_replot"] = "failed"
        return

    statuses = [item.status for item in pdf_result.digitized_items]
    success_count = sum(1 for s in statuses if s == "success")
    failed_count = sum(1 for s in statuses if s == "failed")

    if success_count == len(statuses):
        pdf_result.stage_status["stage3_redigitalize"] = "success"
        pdf_result.stage_status["stage4_replot"] = "success"
    elif success_count > 0 and failed_count > 0:
        pdf_result.stage_status["stage3_redigitalize"] = "partial"
        pdf_result.stage_status["stage4_replot"] = "partial"
    else:
        pdf_result.stage_status["stage3_redigitalize"] = "failed"
        pdf_result.stage_status["stage4_replot"] = "failed"


def _update_run_status(run_result: RunResult) -> None:
    all_statuses: list[str] = []
    for pdf in run_result.pdf_results:
        all_statuses.extend(pdf.stage_status.values())

    if any(s in {"failed"} for s in all_statuses):
        if any(s in {"success", "partial"} for s in all_statuses):
            run_result.status = "completed_with_errors"
        else:
            run_result.status = "failed"
        return

    if any(s in {"partial"} for s in all_statuses):
        run_result.status = "completed_partial"
    else:
        run_result.status = "completed"


def run_pipeline(
    uploaded_files: list[Path],
    settings: PipelineSettings,
    progress_cb: ProgressCB | None = None,
) -> RunResult:
    if not uploaded_files:
        raise ValueError("No uploaded files provided")
    if len(uploaded_files) > settings.batch_limit:
        raise ValueError(f"Upload count exceeds batch limit ({settings.batch_limit})")

    api_key = (settings.openai_api_key or os.getenv("OPENAI_API_KEY", "")).strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required")

    workspace = create_run_workspace()
    run_result = RunResult(run_id=workspace.name, workspace=str(workspace), status="running")
    save_run_manifest(run_result)

    _emit(progress_cb, "run", f"Run workspace created: {workspace}", run_id=run_result.run_id)

    input_paths = copy_input_files(uploaded_files, workspace)
    detected_rows: list[tuple[str, str]] = []

    for idx, pdf_path in enumerate(input_paths, 1):
        pdf_result = PdfResult(pdf_name=pdf_path.name, input_pdf=str(pdf_path))
        run_result.pdf_results.append(pdf_result)
        _emit(
            progress_cb,
            "run",
            f"[{idx}/{len(input_paths)}] Processing {pdf_path.name}",
            pdf_name=pdf_path.name,
            index=idx,
            total=len(input_paths),
        )

        try:
            # Stage 1: detect pages containing PXRD graphs.
            pdf_result.stage_status["stage1_detect_pages"] = "running"
            pages, page_meta = _detect_pages_for_pdf(pdf_path, settings, progress_cb)
            pdf_result.detected_pages = pages
            detected_rows.append((pdf_path.name, ",".join(map(str, pages)) if pages else "-1"))

            graph_pages_pdf_path: Path | None = None
            if pages:
                graph_pages_pdf_path = get_run_path(workspace, "graph_pages") / f"{pdf_path.stem}_graph_pages.pdf"
                _export_graph_pages_pdf(pdf_path, pages, graph_pages_pdf_path)
                pdf_result.graph_pages_pdf = str(graph_pages_pdf_path)
                
                # Write page_meta to a json file in the inputs directory
                meta_out_path = get_run_path(workspace, "detected_pages") / f"{pdf_path.stem}_page_meta.json"
                with open(meta_out_path, "w", encoding="utf-8") as f:
                    import json
                    json.dump(page_meta, f, indent=2, ensure_ascii=False)

            pdf_result.stage_status["stage1_detect_pages"] = "success"
            _emit(
                progress_cb,
                "stage1_detect_pages",
                f"Detected {len(pages)} graph pages in {pdf_path.name}",
                pdf_name=pdf_path.name,
                detected_pages=pages,
            )

            # Stage 2: crop graph panels from graph-pages PDF.
            if graph_pages_pdf_path is None or not graph_pages_pdf_path.exists():
                pdf_result.stage_status["stage2_crop_graphs"] = "skipped"
                _update_pdf_stage_status(pdf_result)
                save_run_manifest(run_result)
                continue

            pdf_result.stage_status["stage2_crop_graphs"] = "running"
            crop_output_root = get_run_path(workspace, "graph_crops")
            crop_manifest_obj = crop_pxrd_graphs.process_pdf(
                pdf_path=graph_pages_pdf_path,
                output_root=crop_output_root,
                settings=settings,
                base_padding_norm=crop_pxrd_graphs.DEFAULT_BASE_PADDING_NORM,
                min_area_ratio=crop_pxrd_graphs.DEFAULT_MIN_AREA_RATIO,
                max_area_ratio=crop_pxrd_graphs.DEFAULT_MAX_AREA_RATIO,
                max_graphs_per_page=crop_pxrd_graphs.DEFAULT_MAX_GRAPHS_PER_PAGE,
                skip_vision=False,
            )
            crop_manifest_path = crop_output_root / graph_pages_pdf_path.stem / "manifest.json"
            pdf_result.crop_manifest = str(crop_manifest_path)
            pdf_result.stage_status["stage2_crop_graphs"] = "success"

            _emit(
                progress_cb,
                "stage2_crop_graphs",
                f"Cropped {crop_manifest_obj.get('total_crops', 0)} graphs for {pdf_path.name}",
                pdf_name=pdf_path.name,
                total_crops=int(crop_manifest_obj.get("total_crops", 0)),
            )

            # Stage 3 + 4: digitize and replot.
            crop_pairs = iter_graph_crop_pairs(crop_manifest_path)
            pdf_result.stage_status["stage3_redigitalize"] = "running"
            pdf_result.stage_status["stage4_replot"] = "running"

            for graph_png, crop_json in crop_pairs:
                item = digitize_graph_image(graph_png, crop_json, settings, manual_axis_override=None)
                pdf_result.digitized_items.append(item)
                _emit(
                    progress_cb,
                    "stage3_redigitalize",
                    f"{pdf_path.name} {graph_png.name}: {item.status}",
                    pdf_name=pdf_path.name,
                    item_id=item.item_id,
                    status=item.status,
                    error=item.error,
                )

            _update_pdf_stage_status(pdf_result)

        except Exception as exc:
            pdf_result.errors.append(str(exc))
            if pdf_result.stage_status["stage1_detect_pages"] in {"pending", "running"}:
                pdf_result.stage_status["stage1_detect_pages"] = "failed"
            elif pdf_result.stage_status["stage2_crop_graphs"] in {"pending", "running"}:
                pdf_result.stage_status["stage2_crop_graphs"] = "failed"
            elif pdf_result.stage_status["stage3_redigitalize"] in {"pending", "running"}:
                pdf_result.stage_status["stage3_redigitalize"] = "failed"
                pdf_result.stage_status["stage4_replot"] = "failed"
            _emit(progress_cb, "error", f"{pdf_path.name} failed: {exc}", pdf_name=pdf_path.name)

        save_run_manifest(run_result)

    detected_csv = get_run_path(workspace, "detected_pages") / "detected_pages.csv"
    write_detected_pages_csv(detected_csv, detected_rows)

    zip_path = build_artifacts_zip(workspace)
    run_result.zip_path = str(zip_path)
    run_result.ended_at = datetime.utcnow().isoformat() + "Z"
    _update_run_status(run_result)
    save_run_manifest(run_result)

    _emit(progress_cb, "run", "Pipeline finished", run_id=run_result.run_id, status=run_result.status)
    return run_result


def rerun_digitization_for_item(
    run_result: RunResult,
    settings: PipelineSettings,
    pdf_name: str,
    item_id: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    progress_cb: ProgressCB | None = None,
) -> RunResult:
    target_pdf: PdfResult | None = None
    target_idx = -1
    for pdf in run_result.pdf_results:
        if pdf.pdf_name == pdf_name:
            target_pdf = pdf
            for i, item in enumerate(pdf.digitized_items):
                if item.item_id == item_id:
                    target_idx = i
                    break
            break

    if target_pdf is None or target_idx < 0:
        raise ValueError(f"Digitized item not found: {pdf_name}/{item_id}")

    old_item: DigitizedItem = target_pdf.digitized_items[target_idx]
    override = {
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
    }
    _emit(
        progress_cb,
        "manual_redigitalize",
        f"Manual redigitization for {pdf_name} / {item_id}",
        pdf_name=pdf_name,
        item_id=item_id,
    )

    new_item = digitize_graph_image(
        graph_png=Path(old_item.graph_png),
        meta_json=Path(old_item.meta_json),
        settings=settings,
        manual_axis_override=override,
    )

    target_pdf.digitized_items[target_idx] = new_item
    _update_pdf_stage_status(target_pdf)
    _update_run_status(run_result)

    workspace = Path(run_result.workspace)
    run_result.zip_path = str(build_artifacts_zip(workspace))
    run_result.ended_at = datetime.utcnow().isoformat() + "Z"
    save_run_manifest(run_result)

    _emit(
        progress_cb,
        "manual_redigitalize",
        f"Manual redigitization result: {new_item.status}",
        pdf_name=pdf_name,
        item_id=item_id,
        status=new_item.status,
    )

    return run_result
