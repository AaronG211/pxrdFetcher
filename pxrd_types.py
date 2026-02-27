from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class PipelineSettings:
    ai_provider: str = "openai"  # "openai" or "gemini"
    model: str = "chatgpt-5.2"
    gemini_model: str = "gemini-3.1-pro-preview"
    batch_limit: int = 10
    vision_dpi: int = 240
    crop_dpi: int = 500
    consensus_passes: int = 3
    panel_split: bool = True
    baseline_correction: bool = True
    savgol_window: int = 17
    savgol_polyorder: int = 3
    crop_dual_pass: bool = True
    save_debug_boxes: bool = True
    max_pages_per_pdf: int | None = None
    openai_api_key: str | None = None
    gemini_api_key: str | None = None


@dataclass
class DigitizedItem:
    item_id: str
    graph_png: str
    meta_json: str
    csv_path: str | None = None
    replot_paths: list[str] = field(default_factory=list)
    qa_overlay_path: str | None = None
    curve_count: int = 0
    axis_source: str = "none"
    status: str = "pending"
    error: str | None = None
    manual_required: bool = False
    axis_x_min: float | None = None
    axis_x_max: float | None = None
    axis_y_min: float | None = None
    axis_y_max: float | None = None
    style: str | None = None
    x_quantity_hint: str | None = None
    y_scale_hint: str | None = None
    qc_overlay_score: float | None = None
    qc_gap_ratio: float | None = None


@dataclass
class PdfResult:
    pdf_name: str
    input_pdf: str
    stage_status: dict[str, str] = field(
        default_factory=lambda: {
            "stage1_detect_pages": "pending",
            "stage2_crop_graphs": "pending",
            "stage3_redigitalize": "pending",
            "stage4_replot": "pending",
        }
    )
    detected_pages: list[int] = field(default_factory=list)
    graph_pages_pdf: str | None = None
    crop_manifest: str | None = None
    digitized_items: list[DigitizedItem] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)


@dataclass
class RunResult:
    run_id: str
    workspace: str
    pdf_results: list[PdfResult] = field(default_factory=list)
    zip_path: str | None = None
    started_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    ended_at: str | None = None
    status: str = "running"
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RunResult":
        pdf_results: list[PdfResult] = []
        for pdf_item in payload.get("pdf_results", []):
            digitized_items = [DigitizedItem(**d) for d in pdf_item.get("digitized_items", [])]
            pdf_copy = dict(pdf_item)
            pdf_copy["digitized_items"] = digitized_items
            pdf_results.append(PdfResult(**pdf_copy))

        out = cls(
            run_id=payload.get("run_id", ""),
            workspace=payload.get("workspace", ""),
            pdf_results=pdf_results,
            zip_path=payload.get("zip_path"),
            started_at=payload.get("started_at", datetime.utcnow().isoformat() + "Z"),
            ended_at=payload.get("ended_at"),
            status=payload.get("status", "unknown"),
            logs=list(payload.get("logs", [])),
        )
        return out
