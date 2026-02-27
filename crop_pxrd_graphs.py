#!/usr/bin/env python3
"""
Crop individual PXRD graph regions from pages in graphs/*.pdf.

Pipeline:
1) Vision detects one or more graph boxes on each page.
2) CV refines each box to avoid clipping (especially left side) and reduce excess.
3) Save cropped PNGs + sidecar JSON + per-PDF manifest.

Input:
- graphs/<stem>_graph_pages.pdf

Output:
- graph_crops/<stem>/page_<n>_graph_<k>.png
- graph_crops/<stem>/page_<n>_graph_<k>.json
- graph_crops/<stem>/manifest.json
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import fitz  # pymupdf
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "graphs"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "graph_crops"

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "chatgpt-5.2").strip() or "chatgpt-5.2"
DEFAULT_VISION_DPI = int(os.getenv("PXRD_CROP_VISION_DPI", "240"))
DEFAULT_CROP_DPI = int(os.getenv("PXRD_CROP_OUTPUT_DPI", "500"))

DEFAULT_MIN_AREA_RATIO = float(os.getenv("PXRD_CROP_MIN_AREA_RATIO", "0.008"))
DEFAULT_MAX_AREA_RATIO = float(os.getenv("PXRD_CROP_MAX_AREA_RATIO", "0.98"))
DEFAULT_MAX_GRAPHS_PER_PAGE = int(os.getenv("PXRD_CROP_MAX_GRAPHS_PER_PAGE", "28"))

DEFAULT_BASE_PADDING_NORM = float(os.getenv("PXRD_CROP_PADDING_NORM", "0.010"))
DEFAULT_LEFT_PAD_MULTIPLIER = float(os.getenv("PXRD_CROP_LEFT_PAD_MULT", "2.2"))
DEFAULT_RIGHT_PAD_MULTIPLIER = float(os.getenv("PXRD_CROP_RIGHT_PAD_MULT", "1.0"))
DEFAULT_TOP_PAD_MULTIPLIER = float(os.getenv("PXRD_CROP_TOP_PAD_MULT", "1.25"))
DEFAULT_BOTTOM_PAD_MULTIPLIER = float(os.getenv("PXRD_CROP_BOTTOM_PAD_MULT", "1.55"))

DEFAULT_SEARCH_EXPAND_NORM = float(os.getenv("PXRD_CROP_REFINE_SEARCH_EXPAND_NORM", "0.16"))
DEFAULT_BORDER_TOUCH_THRESHOLD = float(os.getenv("PXRD_CROP_BORDER_TOUCH_THRESHOLD", "0.014"))
DEFAULT_MAX_EXPAND_ITERS = int(os.getenv("PXRD_CROP_MAX_EXPAND_ITERS", "8"))
DEFAULT_DUAL_PASS = os.getenv("PXRD_CROP_DUAL_PASS", "1").strip() != "0"
DEFAULT_CONSENSUS_PASSES = int(os.getenv("PXRD_CROP_CONSENSUS_PASSES", "3"))
DEFAULT_CONSENSUS_IOU = float(os.getenv("PXRD_CROP_CONSENSUS_IOU", "0.42"))
DEFAULT_CONSENSUS_MIN_SUPPORT_RATIO = float(os.getenv("PXRD_CROP_CONSENSUS_MIN_SUPPORT_RATIO", "0.5"))
DEFAULT_ANCHOR_MARGIN_NORM = float(os.getenv("PXRD_CROP_ANCHOR_MARGIN_NORM", "0.010"))
DEFAULT_QA_TOUCH_RETRY_THRESHOLD = float(os.getenv("PXRD_CROP_QA_TOUCH_RETRY_THRESHOLD", "0.018"))
DEFAULT_QA_MAX_RETRIES = int(os.getenv("PXRD_CROP_QA_MAX_RETRIES", "2"))
DEFAULT_ENABLE_PANEL_SPLIT = os.getenv("PXRD_CROP_ENABLE_PANEL_SPLIT", "1").strip() != "0"
DEFAULT_PANEL_SPLIT_MIN_ASPECT = float(os.getenv("PXRD_CROP_PANEL_SPLIT_MIN_ASPECT", "1.16"))
DEFAULT_PANEL_SPLIT_EDGE_BAND_NORM = float(os.getenv("PXRD_CROP_PANEL_SPLIT_EDGE_BAND_NORM", "0.08"))
DEFAULT_PANEL_SPLIT_MIN_SEGMENT_RATIO = float(os.getenv("PXRD_CROP_PANEL_SPLIT_MIN_SEGMENT_RATIO", "0.075"))
DEFAULT_PANEL_SPLIT_ROW_ZSCORE = float(os.getenv("PXRD_CROP_PANEL_SPLIT_ROW_ZSCORE", "1.28"))
DEFAULT_RIGHT_TIGHTEN_MIN_BLANK_RATIO = float(os.getenv("PXRD_CROP_RIGHT_TIGHTEN_MIN_BLANK_RATIO", "0.13"))
DEFAULT_RIGHT_TIGHTEN_KEEP_RATIO = float(os.getenv("PXRD_CROP_RIGHT_TIGHTEN_KEEP_RATIO", "0.038"))

ANCHOR_KEYS = ("y_axis_x", "x_axis_y", "left_peak_x")

GRAPH_BOX_PROMPT = """Locate every PXRD graph/chart region in this page image.

Return ONLY JSON with this schema:
{
  "graphs": [
    {
      "x0": 0.0,
      "y0": 0.0,
      "x1": 1.0,
      "y1": 1.0,
      "confidence": 0.0,
      "panel_label": "a",
      "y_axis_x": 0.0,
      "x_axis_y": 0.0,
      "left_peak_x": 0.0
    }
  ]
}

Rules:
- Coordinates are normalized [0,1] relative to full page image.
- Include one item for each distinct PXRD graph region on the page.
- Region must include full plotted graph area with axes/ticks and labels; do not clip left edge.
- Better to include a small extra margin than to clip graph content.
- Return anchor hints if visible:
  - y_axis_x: normalized x position of the main y-axis line (or null if unclear)
  - x_axis_y: normalized y position of the main x-axis baseline (or null if unclear)
  - left_peak_x: normalized x of left-most clear PXRD peak (or null if unclear)
- Do not return duplicate boxes.
- confidence is 0..1.
- JSON only. Do not format with markdown blocks like ```json.
"""

GRAPH_BOX_PROMPT_CONSERVATIVE = """Locate every PXRD graph/chart region in this page image.

Return ONLY JSON with this schema:
{
  "graphs": [
    {
      "x0": 0.0,
      "y0": 0.0,
      "x1": 1.0,
      "y1": 1.0,
      "confidence": 0.0,
      "panel_label": "a",
      "y_axis_x": 0.0,
      "x_axis_y": 0.0,
      "left_peak_x": 0.0
    }
  ]
}

Rules:
- Coordinates are normalized [0,1].
- Use slightly generous boxes to avoid clipping any graph pixels.
- Include left and right axis boundaries and baseline/ticks.
- If visible, include y_axis_x / x_axis_y / left_peak_x anchor hints as normalized values.
- Prefer one box per distinct graph region.
- Remove duplicates.
- JSON only. Do not format with markdown blocks like ```json.
"""


def get_graph_pdfs(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        return []
    return sorted([p for p in input_dir.iterdir() if p.suffix.lower() == ".pdf"])


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    if not cleaned.startswith("{"):
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return {}
        cleaned = match.group(0)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _safe_float(value: object, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_optional_norm(value: object) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    if out > 1.5 and out <= 1000.0:
        out = out / 1000.0
    return _clamp01(out)


def _safe_str(value: object, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _safe_bool(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _box_area_norm(box: dict[str, float]) -> float:
    w = max(0.0, box["x1"] - box["x0"])
    h = max(0.0, box["y1"] - box["y0"])
    return w * h


def box_iou(a: dict[str, float], b: dict[str, float]) -> float:
    ix0 = max(a["x0"], b["x0"])
    iy0 = max(a["y0"], b["y0"])
    ix1 = min(a["x1"], b["x1"])
    iy1 = min(a["y1"], b["y1"])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, a["x1"] - a["x0"]) * max(0.0, a["y1"] - a["y0"])
    area_b = max(0.0, b["x1"] - b["x0"]) * max(0.0, b["y1"] - b["y0"])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def box_containment(a: dict[str, float], b: dict[str, float]) -> float:
    ix0 = max(float(a["x0"]), float(b["x0"]))
    iy0 = max(float(a["y0"]), float(b["y0"]))
    ix1 = min(float(a["x1"]), float(b["x1"]))
    iy1 = min(float(a["y1"]), float(b["y1"]))
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, float(a["x1"]) - float(a["x0"])) * max(0.0, float(a["y1"]) - float(a["y0"]))
    area_b = max(0.0, float(b["x1"]) - float(b["x0"])) * max(0.0, float(b["y1"]) - float(b["y0"]))
    min_area = min(area_a, area_b)
    if min_area <= 0:
        return 0.0
    return inter / min_area


def _union_boxes(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {
        "x0": min(a["x0"], b["x0"]),
        "y0": min(a["y0"], b["y0"]),
        "x1": max(a["x1"], b["x1"]),
        "y1": max(a["y1"], b["y1"]),
        "confidence": max(a["confidence"], b["confidence"]),
        "panel_label": a["panel_label"] or b["panel_label"],
    }
    for key in ANCHOR_KEYS:
        va = a.get(key)
        vb = b.get(key)
        if isinstance(va, (float, int)) and isinstance(vb, (float, int)):
            out[key] = float(_clamp01((float(va) + float(vb)) / 2.0))
        elif isinstance(va, (float, int)):
            out[key] = float(_clamp01(float(va)))
        elif isinstance(vb, (float, int)):
            out[key] = float(_clamp01(float(vb)))
    return out


def render_page_for_vision(page: fitz.Page, dpi: int) -> tuple[str, np.ndarray]:
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    png_bytes = pix.tobytes("png")
    image_b64 = base64.b64encode(png_bytes).decode("ascii")

    # PyMuPDF returns RGB bytes when alpha=False and n=3.
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n >= 3:
        bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
    else:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
    return image_b64, bgr


from pxrd_types import PipelineSettings
from google import genai
from google.genai import types

def request_graph_boxes_once(settings: PipelineSettings, image_b64: str, prompt: str) -> list[dict[str, Any]]:
    try:
        if settings.ai_provider == "gemini":
            client = genai.Client(api_key=settings.gemini_api_key)
            image_bytes = base64.b64decode(image_b64)
            
            resp = client.models.generate_content(
                model=settings.gemini_model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                    prompt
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
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ]
            resp = client.chat.completions.create(
                model=settings.model,
                messages=[{"role": "user", "content": content}],
                response_format={"type": "json_object"},
                max_completion_tokens=1200,
                temperature=0.0
            )
            text = resp.choices[0].message.content if resp.choices else ""
    except Exception as exc:
        print(f"    Vision API error: {exc}")
        raise RuntimeError(f"Vision API error: {exc}") from exc

    payload = _extract_json_object(text or "")
    graphs = payload.get("graphs")
    if not isinstance(graphs, list):
        return []
    return [g for g in graphs if isinstance(g, dict)]


def sanitize_boxes(
    raw_boxes: list[dict[str, Any]],
    min_area_ratio: float,
    max_area_ratio: float,
    max_graphs_per_page: int,
) -> list[dict[str, float | str]]:
    def _norm(v: float) -> float:
        return v / 1000.0 if v > 1.5 and v <= 1000.0 else v

    cleaned: list[dict[str, float | str]] = []
    for item in raw_boxes:
        x0 = _clamp01(_norm(_safe_float(item.get("x0"), 0.0)))
        y0 = _clamp01(_norm(_safe_float(item.get("y0"), 0.0)))
        x1 = _clamp01(_norm(_safe_float(item.get("x1"), 1.0)))
        y1 = _clamp01(_norm(_safe_float(item.get("y1"), 1.0)))
        if x1 <= x0 or y1 <= y0:
            continue

        box: dict[str, float | str] = {
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "confidence": max(0.0, min(1.0, _safe_float(item.get("confidence"), 0.5))),
            "panel_label": _safe_str(item.get("panel_label"), ""),
        }
        for key in ANCHOR_KEYS:
            v = _safe_optional_norm(item.get(key))
            if v is not None:
                box[key] = v
        area = _box_area_norm(box)  # type: ignore[arg-type]
        if area < min_area_ratio or area > max_area_ratio:
            continue
        cleaned.append(box)

    if not cleaned:
        return []

    # Sort ascending by area so smaller (inner) boxes are processed first
    cleaned.sort(key=lambda b: max(0.0, float(b["x1"]) - float(b["x0"])) * max(0.0, float(b["y1"]) - float(b["y0"])))

    # NMS style dedup.
    kept: list[dict[str, float | str]] = []
    for candidate in cleaned:
        merged = False
        contained = False
        for idx, existing in enumerate(kept):
            if box_iou(candidate, existing) >= 0.70:  # type: ignore[arg-type]
                kept[idx] = _union_boxes(existing, candidate)  # type: ignore[arg-type]
                merged = True
                break
            elif box_containment(candidate, existing) >= 0.90:  # type: ignore[arg-type]
                # candidate is larger and heavily overlaps with an inner box, so we discard it
                contained = True
                break
        if not merged and not contained:
            kept.append(candidate)

    kept.sort(key=lambda b: float(b["confidence"]), reverse=True)
    kept = kept[:max_graphs_per_page]
    kept.sort(key=lambda b: ((float(b["y0"]) + float(b["y1"])) / 2.0, (float(b["x0"]) + float(b["x1"])) / 2.0))
    return kept


def request_graph_boxes(
    settings: PipelineSettings,
    image_b64: str,
    min_area_ratio: float,
    max_area_ratio: float,
    max_graphs_per_page: int,
) -> list[dict[str, float | str]]:
    passes = max(1, settings.consensus_passes)
    pass_results: list[list[dict[str, float | str]]] = []

    for _ in range(passes):
        raw_primary = request_graph_boxes_once(settings, image_b64, GRAPH_BOX_PROMPT)
        merged_raw = list(raw_primary)

        if settings.crop_dual_pass:
            raw_secondary = request_graph_boxes_once(settings, image_b64, GRAPH_BOX_PROMPT_CONSERVATIVE)
            merged_raw.extend(raw_secondary)

        cleaned = sanitize_boxes(
            raw_boxes=merged_raw,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
            max_graphs_per_page=max_graphs_per_page * 2,
        )
        pass_results.append(cleaned)

    flattened: list[tuple[int, dict[str, float | str]]] = []
    for pass_idx, boxes in enumerate(pass_results):
        for box in boxes:
            flattened.append((pass_idx, box))

    if not flattened:
        return []

    min_support = max(1, min(passes, int(math.ceil(DEFAULT_CONSENSUS_MIN_SUPPORT_RATIO * passes))))
    clustered = cluster_consensus_boxes(flattened, iou_threshold=DEFAULT_CONSENSUS_IOU)

    consensus_boxes: list[dict[str, float | str]] = []
    for cluster in clustered:
        agg = aggregate_consensus_cluster(cluster, min_support=min_support)
        if agg is not None:
            consensus_boxes.append(agg)

    if not consensus_boxes:
        consensus_boxes = [box for _, box in flattened]

    return sanitize_boxes(
        raw_boxes=consensus_boxes,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
        max_graphs_per_page=max_graphs_per_page,
    )


def cluster_consensus_boxes(
    detections: list[tuple[int, dict[str, float | str]]],
    iou_threshold: float,
) -> list[list[tuple[int, dict[str, float | str]]]]:
    clusters: list[list[tuple[int, dict[str, float | str]]]] = []
    ordered = sorted(detections, key=lambda item: float(item[1]["confidence"]), reverse=True)

    for pass_id, box in ordered:
        best_cluster_idx = -1
        best_score = 0.0
        for idx, cluster in enumerate(clusters):
            score = max(box_iou(box, existing) for _, existing in cluster)  # type: ignore[arg-type]
            if score > best_score:
                best_score = score
                best_cluster_idx = idx

        if best_cluster_idx >= 0 and best_score >= iou_threshold:
            clusters[best_cluster_idx].append((pass_id, box))
        else:
            clusters.append([(pass_id, box)])

    return clusters


def aggregate_consensus_cluster(
    cluster: list[tuple[int, dict[str, float | str]]],
    min_support: int,
) -> dict[str, float | str] | None:
    support = len({pass_id for pass_id, _ in cluster})
    if support < min_support:
        return None

    boxes = [box for _, box in cluster]
    x0 = min(float(b["x0"]) for b in boxes)
    y0 = min(float(b["y0"]) for b in boxes)
    x1_values = np.array([float(b["x1"]) for b in boxes], dtype=np.float32)
    y1 = max(float(b["y1"]) for b in boxes)

    # Conservative on left/top/bottom. Right side uses median to suppress over-wide crops.
    x1 = float(np.median(x1_values))
    if x1 <= x0:
        x1 = min(1.0, x0 + 0.002)

    conf_values = np.array([float(b["confidence"]) for b in boxes], dtype=np.float32)
    base_conf = float(np.mean(conf_values))
    support_bonus = min(0.25, 0.05 * max(0, support - 1))
    confidence = max(0.0, min(1.0, base_conf + support_bonus))

    labels = [str(b.get("panel_label", "")).strip() for b in boxes if str(b.get("panel_label", "")).strip()]
    panel_label = Counter(labels).most_common(1)[0][0] if labels else ""

    out: dict[str, float | str] = {
        "x0": _clamp01(x0),
        "y0": _clamp01(y0),
        "x1": _clamp01(x1),
        "y1": _clamp01(y1),
        "confidence": confidence,
        "panel_label": panel_label,
    }

    for key in ANCHOR_KEYS:
        values = [float(b[key]) for b in boxes if isinstance(b.get(key), (float, int))]
        if values:
            out[key] = _clamp01(float(np.median(np.array(values, dtype=np.float32))))

    return out


def norm_box_to_px(box: dict[str, float | str], width: int, height: int) -> dict[str, int]:
    x0 = int(round(float(box["x0"]) * (width - 1)))
    y0 = int(round(float(box["y0"]) * (height - 1)))
    x1 = int(round(float(box["x1"]) * width))
    y1 = int(round(float(box["y1"]) * height))
    x0 = max(0, min(width - 2, x0))
    y0 = max(0, min(height - 2, y0))
    x1 = max(x0 + 1, min(width, x1))
    y1 = max(y0 + 1, min(height, y1))
    return {"left": x0, "top": y0, "right": x1, "bottom": y1}


def px_box_to_norm(px: dict[str, int], width: int, height: int, template: dict[str, float | str]) -> dict[str, float | str]:
    return {
        "x0": _clamp01(px["left"] / max(1.0, float(width - 1))),
        "y0": _clamp01(px["top"] / max(1.0, float(height - 1))),
        "x1": _clamp01(px["right"] / max(1.0, float(width))),
        "y1": _clamp01(px["bottom"] / max(1.0, float(height))),
        "confidence": float(template["confidence"]),
        "panel_label": _safe_str(template.get("panel_label"), ""),
    }


def clip_px_box(px: dict[str, int], width: int, height: int) -> dict[str, int]:
    left = max(0, min(width - 2, px["left"]))
    top = max(0, min(height - 2, px["top"]))
    right = max(left + 1, min(width, px["right"]))
    bottom = max(top + 1, min(height, px["bottom"]))
    return {"left": left, "top": top, "right": right, "bottom": bottom}


def expand_px_box(px: dict[str, int], pad_x: int, pad_y: int, width: int, height: int) -> dict[str, int]:
    return clip_px_box(
        {
            "left": px["left"] - pad_x,
            "top": px["top"] - pad_y,
            "right": px["right"] + pad_x,
            "bottom": px["bottom"] + pad_y,
        },
        width,
        height,
    )


def make_content_mask(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Keep dark lines/text, colored traces, and structural edges.
    dark_mask = cv2.inRange(gray, 0, 232)
    sat_mask = cv2.inRange(hsv, (0, 36, 22), (179, 255, 255))
    edges = cv2.Canny(gray, 70, 170)

    mask = cv2.bitwise_or(dark_mask, sat_mask)
    mask = cv2.bitwise_or(mask, edges)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def _rect_intersection(a: dict[str, int], b: dict[str, int]) -> int:
    ix0 = max(a["left"], b["left"])
    iy0 = max(a["top"], b["top"])
    ix1 = min(a["right"], b["right"])
    iy1 = min(a["bottom"], b["bottom"])
    return max(0, ix1 - ix0) * max(0, iy1 - iy0)


def component_bbox(mask: np.ndarray, init_local: dict[str, int]) -> dict[str, int] | None:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels <= 1:
        return None

    h, w = mask.shape
    min_area = max(20, int(0.00035 * h * w))
    init_area = max(1, (init_local["right"] - init_local["left"]) * (init_local["bottom"] - init_local["top"]))

    selected: list[dict[str, int]] = []
    init_expanded = {
        "left": max(0, init_local["left"] - max(6, (init_local["right"] - init_local["left"]) // 8)),
        "top": max(0, init_local["top"] - max(6, (init_local["bottom"] - init_local["top"]) // 8)),
        "right": min(w, init_local["right"] + max(6, (init_local["right"] - init_local["left"]) // 8)),
        "bottom": min(h, init_local["bottom"] + max(6, (init_local["bottom"] - init_local["top"]) // 8)),
    }

    for idx in range(1, n_labels):
        x, y, ww, hh, area = stats[idx].tolist()
        if area < min_area:
            continue
        rect = {"left": x, "top": y, "right": x + ww, "bottom": y + hh}
        inter = _rect_intersection(rect, init_expanded)
        if inter <= 0:
            continue

        # Reject giant irrelevant components that dwarf initial detection.
        rect_area = max(1, ww * hh)
        if rect_area > 8 * init_area and inter < 0.15 * init_area:
            continue

        selected.append(rect)

    if not selected:
        return None

    left = min(r["left"] for r in selected)
    top = min(r["top"] for r in selected)
    right = max(r["right"] for r in selected)
    bottom = max(r["bottom"] for r in selected)
    return {"left": left, "top": top, "right": right, "bottom": bottom}


def detect_border_lines(gray: np.ndarray, init_local: dict[str, int]) -> dict[str, int | None]:
    h, w = gray.shape
    edges = cv2.Canny(gray, 75, 170)
    min_v_len = max(24, int(0.45 * max(1, init_local["bottom"] - init_local["top"])))
    min_h_len = max(24, int(0.45 * max(1, init_local["right"] - init_local["left"])))

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=65,
        minLineLength=max(18, min(min_v_len, min_h_len) // 2),
        maxLineGap=10,
    )

    out: dict[str, int | None] = {"left": None, "right": None, "top": None, "bottom": None}
    if lines is None:
        return out

    init_left = init_local["left"]
    init_right = init_local["right"]
    init_top = init_local["top"]
    init_bottom = init_local["bottom"]
    init_w = max(1, init_right - init_left)
    init_h = max(1, init_bottom - init_top)

    vertical_candidates: list[tuple[int, int]] = []  # (x, length)
    horizontal_candidates: list[tuple[int, int]] = []  # (y, length)

    for line in lines[:, 0]:
        x1, y1, x2, y2 = map(int, line.tolist())
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dx <= 3 and dy >= min_v_len:
            x = int(round((x1 + x2) / 2))
            vertical_candidates.append((x, dy))
        elif dy <= 3 and dx >= min_h_len:
            y = int(round((y1 + y2) / 2))
            horizontal_candidates.append((y, dx))

    if vertical_candidates:
        left_zone = [c for c in vertical_candidates if c[0] <= init_left + int(0.28 * init_w)]
        right_zone = [c for c in vertical_candidates if c[0] >= init_right - int(0.28 * init_w)]

        if left_zone:
            left_zone.sort(key=lambda item: (abs(item[0] - init_left), -item[1]))
            out["left"] = left_zone[0][0]
        if right_zone:
            right_zone.sort(key=lambda item: (abs(item[0] - init_right), -item[1]))
            out["right"] = right_zone[0][0]

    if horizontal_candidates:
        top_zone = [c for c in horizontal_candidates if c[0] <= init_top + int(0.28 * init_h)]
        bottom_zone = [c for c in horizontal_candidates if c[0] >= init_bottom - int(0.28 * init_h)]

        if top_zone:
            top_zone.sort(key=lambda item: (abs(item[0] - init_top), -item[1]))
            out["top"] = top_zone[0][0]
        if bottom_zone:
            bottom_zone.sort(key=lambda item: (abs(item[0] - init_bottom), -item[1]))
            out["bottom"] = bottom_zone[0][0]

    return out


def border_touch_expand(
    full_mask: np.ndarray,
    px: dict[str, int],
    width: int,
    height: int,
    touch_threshold: float,
    max_iters: int,
) -> dict[str, int]:
    box = clip_px_box(px, width, height)

    for _ in range(max_iters):
        crop = full_mask[box["top"]:box["bottom"], box["left"]:box["right"]]
        if crop.size == 0:
            break

        ch, cw = crop.shape
        edge = max(2, int(0.012 * min(ch, cw)))
        left_touch = float(np.mean(crop[:, :edge] > 0))
        right_touch = float(np.mean(crop[:, max(0, cw - edge):] > 0))
        top_touch = float(np.mean(crop[:edge, :] > 0))
        bottom_touch = float(np.mean(crop[max(0, ch - edge):, :] > 0))

        step_x = max(2, int(0.025 * cw))
        step_y = max(2, int(0.025 * ch))

        changed = False

        # Left side: stronger expansion to avoid clipping.
        if left_touch > touch_threshold and box["left"] > 0:
            box["left"] = max(0, box["left"] - int(round(step_x * 1.5)))
            changed = True

        if right_touch > touch_threshold and box["right"] < width:
            box["right"] = min(width, box["right"] + step_x)
            changed = True

        if top_touch > touch_threshold and box["top"] > 0:
            box["top"] = max(0, box["top"] - step_y)
            changed = True

        if bottom_touch > touch_threshold and box["bottom"] < height:
            box["bottom"] = min(height, box["bottom"] + int(round(step_y * 1.15)))
            changed = True

        box = clip_px_box(box, width, height)
        if not changed:
            break

    return box


def trim_excess_blank(full_mask: np.ndarray, px: dict[str, int]) -> dict[str, int]:
    """
    Reduce obvious empty margin mostly on the right/top/bottom.
    Left side is intentionally preserved (do not aggressively trim left).
    """
    box = dict(px)
    crop = full_mask[box["top"]:box["bottom"], box["left"]:box["right"]]
    if crop.size == 0:
        return box

    ch, cw = crop.shape
    if ch < 6 or cw < 6:
        return box

    col_density = np.mean(crop > 0, axis=0)
    row_density = np.mean(crop > 0, axis=1)
    col_thr = max(0.0025, 0.18 * float(np.mean(col_density)))
    row_thr = max(0.0025, 0.18 * float(np.mean(row_density)))

    nz_cols = np.where(col_density > col_thr)[0]
    nz_rows = np.where(row_density > row_thr)[0]
    if nz_cols.size == 0 or nz_rows.size == 0:
        return box

    # Right blank trimming.
    right_blank = int(cw - 1 - nz_cols[-1])
    keep_right = max(8, int(0.04 * cw))
    if right_blank > max(14, int(0.14 * cw)):
        shrink = right_blank - keep_right
        box["right"] = max(box["left"] + 2, box["right"] - shrink)

    # Top/bottom trimming (mild).
    top_blank = int(nz_rows[0])
    bottom_blank = int(ch - 1 - nz_rows[-1])
    keep_vertical = max(6, int(0.035 * ch))

    if top_blank > max(12, int(0.12 * ch)):
        shrink = top_blank - keep_vertical
        box["top"] = min(box["bottom"] - 2, box["top"] + shrink)
    if bottom_blank > max(12, int(0.12 * ch)):
        shrink = bottom_blank - keep_vertical
        box["bottom"] = max(box["top"] + 2, box["bottom"] - shrink)

    return box


def _smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    if values.size <= 2:
        return values.astype(np.float32, copy=False)
    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    kernel = np.ones(w, dtype=np.float32) / float(w)
    return np.convolve(values.astype(np.float32, copy=False), kernel, mode="same")


def _group_sorted_indices(indices: np.ndarray, max_gap: int) -> list[np.ndarray]:
    if indices.size == 0:
        return []
    out: list[np.ndarray] = []
    start = 0
    for i in range(1, indices.size):
        if int(indices[i]) - int(indices[i - 1]) > max_gap:
            out.append(indices[start:i])
            start = i
    out.append(indices[start:])
    return out


def tighten_right_with_center_band(full_mask: np.ndarray, px: dict[str, int]) -> dict[str, int]:
    """
    Tighten right boundary using center-band content only.
    This avoids over-crop caused by decorative objects near the top/right.
    """
    box = dict(px)
    crop = full_mask[box["top"]:box["bottom"], box["left"]:box["right"]]
    if crop.size == 0:
        return box

    ch, cw = crop.shape
    if ch < 8 or cw < 8:
        return box

    y0 = int(round(DEFAULT_PANEL_SPLIT_EDGE_BAND_NORM * ch))
    y1 = int(round((1.0 - DEFAULT_PANEL_SPLIT_EDGE_BAND_NORM) * ch))
    if y1 - y0 < 4:
        y0, y1 = 0, ch
    center = crop[y0:y1, :]

    col_density = np.mean(center > 0, axis=0).astype(np.float32)
    smooth = _smooth_1d(col_density, window=max(5, int(round(0.02 * cw))))
    thr = max(0.0025, 0.22 * float(np.mean(smooth)))
    nz = np.where(smooth > thr)[0]
    if nz.size == 0:
        return box

    last_col = int(nz[-1])
    trailing_blank = int(cw - 1 - last_col)
    keep_right = max(8, int(round(DEFAULT_RIGHT_TIGHTEN_KEEP_RATIO * cw)))
    if trailing_blank > max(12, int(round(DEFAULT_RIGHT_TIGHTEN_MIN_BLANK_RATIO * cw))):
        shrink = trailing_blank - keep_right
        box["right"] = max(box["left"] + 2, box["right"] - shrink)
    return box


def split_multi_panel_box(
    full_mask: np.ndarray,
    px: dict[str, int],
    width: int,
    height: int,
    base_padding_norm: float,
) -> list[dict[str, int]]:
    """
    Split a tall box into stacked panel boxes by detecting strong horizontal separators.
    """
    box = clip_px_box(px, width, height)
    bw = max(1, box["right"] - box["left"])
    bh = max(1, box["bottom"] - box["top"])
    if bh < max(80, int(0.12 * height)):
        return [box]
    if (bh / float(max(1, bw))) < DEFAULT_PANEL_SPLIT_MIN_ASPECT:
        return [box]

    crop = full_mask[box["top"]:box["bottom"], box["left"]:box["right"]]
    if crop.size == 0:
        return [box]
    ch, cw = crop.shape
    if ch < 20 or cw < 20:
        return [box]

    x0 = int(round(DEFAULT_PANEL_SPLIT_EDGE_BAND_NORM * cw))
    x1 = int(round((1.0 - DEFAULT_PANEL_SPLIT_EDGE_BAND_NORM) * cw))
    if x1 - x0 < 8:
        x0, x1 = 0, cw
    center = crop[:, x0:x1]

    row_density = np.mean(center > 0, axis=1).astype(np.float32)
    smooth = _smooth_1d(row_density, window=max(5, int(round(0.02 * ch))))
    mean_val = float(np.mean(smooth))
    std_val = float(np.std(smooth))
    thr = max(0.06, mean_val + DEFAULT_PANEL_SPLIT_ROW_ZSCORE * std_val)

    strong_rows = np.where(smooth > thr)[0]
    groups = _group_sorted_indices(strong_rows, max_gap=max(2, int(round(0.006 * ch))))
    separators: list[int] = []
    edge_exclude = max(3, int(round(0.03 * ch)))
    for g in groups:
        if g.size == 0:
            continue
        mid = int(np.median(g))
        if mid <= edge_exclude or mid >= ch - edge_exclude:
            continue
        separators.append(mid)
    separators = sorted(set(separators))
    if len(separators) < 2:
        return [box]

    boundaries = [0] + separators + [ch - 1]
    min_seg_h = max(24, int(round(DEFAULT_PANEL_SPLIT_MIN_SEGMENT_RATIO * ch)))
    candidates: list[dict[str, int]] = []
    seg_heights: list[int] = []
    for idx in range(len(boundaries) - 1):
        t = boundaries[idx]
        b = boundaries[idx + 1] + 1
        seg_h = b - t
        if seg_h < min_seg_h:
            continue

        seg = (crop[t:b, :] > 0).astype(np.uint8)
        if seg.size == 0:
            continue
        if float(np.mean(seg)) < 0.0025:
            continue

        sy0 = int(round(0.08 * seg_h))
        sy1 = int(round(0.92 * seg_h))
        if sy1 - sy0 < 4:
            sy0, sy1 = 0, seg_h
        seg_center = seg[sy0:sy1, :]
        col_density = np.mean(seg_center > 0, axis=0).astype(np.float32)
        col_smooth = _smooth_1d(col_density, window=max(5, int(round(0.02 * cw))))
        col_thr = max(0.0025, 0.20 * float(np.mean(col_smooth)))
        nz_cols = np.where(col_smooth > col_thr)[0]
        if nz_cols.size > 0:
            l = max(0, int(nz_cols[0]) - max(4, int(round(0.012 * cw))))
            r = min(cw, int(nz_cols[-1]) + 1 + max(4, int(round(0.010 * cw))))
        else:
            l, r = 0, cw

        if r - l < max(24, int(round(0.20 * cw))):
            l, r = 0, cw

        ov_y = max(3, int(round(0.01 * ch)))
        cand = {
            "left": box["left"] + l - max(3, int(round(0.008 * cw))),
            "top": box["top"] + t - ov_y,
            "right": box["left"] + r + max(2, int(round(0.006 * cw))),
            "bottom": box["top"] + b + ov_y,
        }
        cand = clip_px_box(cand, width, height)
        candidates.append(cand)
        seg_heights.append(seg_h)

    if len(candidates) < 2:
        return [box]
    median_h = float(np.median(np.array(seg_heights, dtype=np.float32))) if seg_heights else float(ch)
    if median_h > 0.62 * float(ch):
        return [box]

    tuned: list[dict[str, int]] = []
    for cand in candidates:
        cur = add_asymmetric_padding(
            cand,
            width,
            height,
            base_padding_norm=max(0.004, base_padding_norm * 0.55),
        )
        cur = border_touch_expand(
            full_mask=full_mask,
            px=cur,
            width=width,
            height=height,
            touch_threshold=max(0.010, DEFAULT_BORDER_TOUCH_THRESHOLD),
            max_iters=max(2, DEFAULT_MAX_EXPAND_ITERS // 3),
        )
        cur = trim_excess_blank(full_mask, cur)
        cur = tighten_right_with_center_band(full_mask, cur)
        cur = clip_px_box(cur, width, height)
        tuned.append(cur)

    tuned.sort(key=lambda b: (b["top"], b["left"]))
    merged: list[dict[str, int]] = []
    for cand in tuned:
        if not merged:
            merged.append(cand)
            continue
        prev = merged[-1]
        inter = _rect_intersection(prev, cand)
        prev_area = max(1, (prev["right"] - prev["left"]) * (prev["bottom"] - prev["top"]))
        cand_area = max(1, (cand["right"] - cand["left"]) * (cand["bottom"] - cand["top"]))
        overlap = inter / float(min(prev_area, cand_area))
        if overlap >= 0.72:
            merged[-1] = {
                "left": min(prev["left"], cand["left"]),
                "top": min(prev["top"], cand["top"]),
                "right": max(prev["right"], cand["right"]),
                "bottom": max(prev["bottom"], cand["bottom"]),
            }
        else:
            merged.append(cand)

    return merged if len(merged) >= 2 else [box]


def add_asymmetric_padding(px: dict[str, int], width: int, height: int, base_padding_norm: float) -> dict[str, int]:
    bw = max(1, px["right"] - px["left"])
    bh = max(1, px["bottom"] - px["top"])

    base_x = max(4, int(round(base_padding_norm * bw)))
    base_y = max(4, int(round(base_padding_norm * bh)))

    pad_left = max(6, int(round(base_x * DEFAULT_LEFT_PAD_MULTIPLIER)))
    pad_right = max(4, int(round(base_x * DEFAULT_RIGHT_PAD_MULTIPLIER)))
    pad_top = max(4, int(round(base_y * DEFAULT_TOP_PAD_MULTIPLIER)))
    pad_bottom = max(5, int(round(base_y * DEFAULT_BOTTOM_PAD_MULTIPLIER)))

    padded = {
        "left": px["left"] - pad_left,
        "top": px["top"] - pad_top,
        "right": px["right"] + pad_right,
        "bottom": px["bottom"] + pad_bottom,
    }
    return clip_px_box(padded, width, height)


def edge_touch_ratios(full_mask: np.ndarray, px: dict[str, int]) -> dict[str, float]:
    crop = full_mask[px["top"]:px["bottom"], px["left"]:px["right"]]
    if crop.size == 0:
        return {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}

    ch, cw = crop.shape
    edge = max(2, int(0.012 * min(ch, cw)))
    return {
        "left": float(np.mean(crop[:, :edge] > 0)),
        "right": float(np.mean(crop[:, max(0, cw - edge):] > 0)),
        "top": float(np.mean(crop[:edge, :] > 0)),
        "bottom": float(np.mean(crop[max(0, ch - edge):, :] > 0)),
    }


def apply_anchor_guardrails(
    px: dict[str, int],
    ai_box: dict[str, float | str],
    width: int,
    height: int,
) -> dict[str, int]:
    out = dict(px)
    bw = max(1, out["right"] - out["left"])
    bh = max(1, out["bottom"] - out["top"])
    margin_x = max(4, int(round(DEFAULT_ANCHOR_MARGIN_NORM * bw)))
    margin_y = max(4, int(round(DEFAULT_ANCHOR_MARGIN_NORM * bh)))

    left_anchors: list[int] = []
    for key in ("y_axis_x", "left_peak_x"):
        anchor = ai_box.get(key)
        if isinstance(anchor, (float, int)):
            left_anchors.append(int(round(float(anchor) * (width - 1))))
    if left_anchors:
        target_left = min(left_anchors) - margin_x
        if out["left"] > target_left:
            out["left"] = target_left

    x_axis_anchor = ai_box.get("x_axis_y")
    if isinstance(x_axis_anchor, (float, int)):
        baseline = int(round(float(x_axis_anchor) * height))
        target_bottom = baseline + margin_y
        if out["bottom"] < target_bottom:
            out["bottom"] = target_bottom

    return clip_px_box(out, width, height)


def qa_retry_expand_if_touching(
    full_mask: np.ndarray,
    px: dict[str, int],
    width: int,
    height: int,
    touch_threshold: float,
    max_retries: int,
) -> dict[str, int]:
    out = clip_px_box(px, width, height)

    for _ in range(max_retries):
        ratios = edge_touch_ratios(full_mask, out)
        if max(ratios.values()) <= touch_threshold:
            break

        bw = max(1, out["right"] - out["left"])
        bh = max(1, out["bottom"] - out["top"])
        step_x = max(4, int(round(0.05 * bw)))
        step_y = max(4, int(round(0.05 * bh)))

        if ratios["left"] > touch_threshold and out["left"] > 0:
            out["left"] -= int(round(step_x * 1.6))
        if ratios["right"] > touch_threshold and out["right"] < width:
            out["right"] += step_x
        if ratios["top"] > touch_threshold and out["top"] > 0:
            out["top"] -= step_y
        if ratios["bottom"] > touch_threshold and out["bottom"] < height:
            out["bottom"] += int(round(step_y * 1.2))

        out = clip_px_box(out, width, height)
        out = border_touch_expand(
            full_mask=full_mask,
            px=out,
            width=width,
            height=height,
            touch_threshold=max(DEFAULT_BORDER_TOUCH_THRESHOLD * 0.8, 0.008),
            max_iters=max(2, DEFAULT_MAX_EXPAND_ITERS // 2),
        )
        out = clip_px_box(out, width, height)

    return out


def refine_box_with_cv(
    page_bgr: np.ndarray,
    full_mask: np.ndarray,
    ai_box: dict[str, float | str],
    base_padding_norm: float,
) -> dict[str, float | str]:
    h, w = page_bgr.shape[:2]
    init = norm_box_to_px(ai_box, w, h)

    init_w = max(1, init["right"] - init["left"])
    init_h = max(1, init["bottom"] - init["top"])

    search_pad_x = max(20, int(round(DEFAULT_SEARCH_EXPAND_NORM * init_w)))
    search_pad_y = max(20, int(round(DEFAULT_SEARCH_EXPAND_NORM * init_h)))
    search = expand_px_box(init, search_pad_x, search_pad_y, w, h)

    sub_bgr = page_bgr[search["top"]:search["bottom"], search["left"]:search["right"]]
    sub_gray = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)
    sub_mask = full_mask[search["top"]:search["bottom"], search["left"]:search["right"]]

    init_local = {
        "left": init["left"] - search["left"],
        "top": init["top"] - search["top"],
        "right": init["right"] - search["left"],
        "bottom": init["bottom"] - search["top"],
    }

    refined = dict(init)

    comp = component_bbox(sub_mask, init_local)
    if comp is not None:
        comp_abs = {
            "left": search["left"] + comp["left"],
            "top": search["top"] + comp["top"],
            "right": search["left"] + comp["right"],
            "bottom": search["top"] + comp["bottom"],
        }
        refined["left"] = min(refined["left"], comp_abs["left"])
        refined["top"] = min(refined["top"], comp_abs["top"])
        refined["right"] = max(refined["right"], comp_abs["right"])
        refined["bottom"] = max(refined["bottom"], comp_abs["bottom"])

    lines = detect_border_lines(sub_gray, init_local)

    if lines["left"] is not None:
        left_abs = search["left"] + int(lines["left"])
        refined["left"] = min(refined["left"], left_abs)

    if lines["right"] is not None:
        right_abs = search["left"] + int(lines["right"]) + 1
        # Strong tightening when AI right side is too loose.
        if refined["right"] - right_abs > max(14, int(0.20 * init_w)):
            refined["right"] = right_abs
        else:
            refined["right"] = max(refined["right"], right_abs)

    if lines["top"] is not None:
        top_abs = search["top"] + int(lines["top"])
        refined["top"] = min(refined["top"], top_abs)

    if lines["bottom"] is not None:
        bottom_abs = search["top"] + int(lines["bottom"]) + 1
        if refined["bottom"] - bottom_abs > max(14, int(0.20 * init_h)):
            refined["bottom"] = bottom_abs
        else:
            refined["bottom"] = max(refined["bottom"], bottom_abs)

    refined = clip_px_box(refined, w, h)

    # Add asymmetric safety margin first.
    refined = add_asymmetric_padding(refined, w, h, base_padding_norm=base_padding_norm)

    # Expand further if content touches borders (anti-clipping safeguard).
    refined = border_touch_expand(
        full_mask=full_mask,
        px=refined,
        width=w,
        height=h,
        touch_threshold=DEFAULT_BORDER_TOUCH_THRESHOLD,
        max_iters=DEFAULT_MAX_EXPAND_ITERS,
    )

    # Trim obvious extra blank area, mostly right/top/bottom.
    refined = trim_excess_blank(full_mask, refined)
    refined = tighten_right_with_center_band(full_mask, refined)
    refined = clip_px_box(refined, w, h)

    # Ensure refined box isn't unrealistically small compared with AI proposal.
    final_w = max(1, refined["right"] - refined["left"])
    final_h = max(1, refined["bottom"] - refined["top"])
    min_w = max(12, int(0.62 * init_w))
    min_h = max(12, int(0.62 * init_h))
    if final_w < min_w or final_h < min_h:
        refined = add_asymmetric_padding(init, w, h, base_padding_norm=max(base_padding_norm, 0.012))
        refined = border_touch_expand(
            full_mask=full_mask,
            px=refined,
            width=w,
            height=h,
            touch_threshold=DEFAULT_BORDER_TOUCH_THRESHOLD,
            max_iters=max(3, DEFAULT_MAX_EXPAND_ITERS // 2),
        )
        refined = clip_px_box(refined, w, h)

    refined = apply_anchor_guardrails(refined, ai_box=ai_box, width=w, height=h)
    refined = qa_retry_expand_if_touching(
        full_mask=full_mask,
        px=refined,
        width=w,
        height=h,
        touch_threshold=DEFAULT_QA_TOUCH_RETRY_THRESHOLD,
        max_retries=max(0, DEFAULT_QA_MAX_RETRIES),
    )
    refined = trim_excess_blank(full_mask, refined)
    refined = tighten_right_with_center_band(full_mask, refined)
    refined = clip_px_box(refined, w, h)

    return px_box_to_norm(refined, w, h, template=ai_box)


def box_to_page_rect(box: dict[str, float | str], page: fitz.Page) -> fitz.Rect:
    rect = page.rect
    x0 = rect.x0 + float(box["x0"]) * rect.width
    y0 = rect.y0 + float(box["y0"]) * rect.height
    x1 = rect.x0 + float(box["x1"]) * rect.width
    y1 = rect.y0 + float(box["y1"]) * rect.height
    crop = fitz.Rect(x0, y0, x1, y1)
    return crop & rect


def save_crop_png(page: fitz.Page, crop_rect: fitz.Rect, out_path: Path, dpi: int) -> tuple[int, int]:
    pix = page.get_pixmap(clip=crop_rect, dpi=dpi, alpha=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(out_path)
    return pix.width, pix.height


def save_debug_overlay(
    page_bgr: np.ndarray,
    ai_boxes: list[dict[str, float | str]],
    final_boxes: list[dict[str, float | str]],
    out_path: Path,
) -> None:
    overlay = page_bgr.copy()
    h, w = overlay.shape[:2]

    for idx, box in enumerate(ai_boxes, 1):
        px = norm_box_to_px(box, w, h)
        cv2.rectangle(overlay, (px["left"], px["top"]), (px["right"], px["bottom"]), (0, 0, 255), 2)
        cv2.putText(
            overlay,
            f"AI {idx}",
            (px["left"] + 3, max(15, px["top"] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    for idx, box in enumerate(final_boxes, 1):
        px = norm_box_to_px(box, w, h)
        cv2.rectangle(overlay, (px["left"], px["top"]), (px["right"], px["bottom"]), (0, 190, 40), 2)
        cv2.putText(
            overlay,
            f"Final {idx}",
            (px["left"] + 3, min(h - 6, px["bottom"] + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 160, 30),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def process_pdf(
    pdf_path: Path,
    output_root: Path,
    settings: PipelineSettings,
    base_padding_norm: float,
    min_area_ratio: float,
    max_area_ratio: float,
    max_graphs_per_page: int,
    skip_vision: bool,
) -> dict[str, Any]:
    out_dir = output_root / pdf_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "source_pdf": str(pdf_path),
        "model": settings.model if settings.ai_provider == "openai" else settings.gemini_model,
        "vision_dpi": settings.vision_dpi,
        "crop_dpi": settings.crop_dpi,
        "base_padding_norm": base_padding_norm,
        "dual_pass": settings.crop_dual_pass,
        "consensus_passes": settings.consensus_passes,
        "panel_split_enabled": settings.panel_split,
        "pages": [],
        "total_crops": 0,
    }

    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        page_indices = range(total_pages) if settings.max_pages_per_pdf is None else range(min(total_pages, max(0, settings.max_pages_per_pdf)))

        for page_idx in page_indices:
            page = doc[page_idx]
            page_no = page_idx + 1

            ai_boxes: list[dict[str, float | str]] = []
            final_boxes: list[dict[str, float | str]] = []
            page_bgr: np.ndarray | None = None

            if skip_vision:
                ai_boxes = [
                    {
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "confidence": 0.0,
                        "panel_label": "full_page_fallback",
                    }
                ]
                final_boxes = list(ai_boxes)
            else:
                image_b64, page_bgr = render_page_for_vision(page, dpi=settings.vision_dpi)
                ai_boxes = request_graph_boxes(
                    settings=settings,
                    image_b64=image_b64,
                    min_area_ratio=min_area_ratio,
                    max_area_ratio=max_area_ratio,
                    max_graphs_per_page=max_graphs_per_page,
                )

                if ai_boxes:
                    full_mask = make_content_mask(page_bgr)
                    for box in ai_boxes:
                        if settings.ai_provider == "gemini":
                            refined = box
                        else:
                            refined = refine_box_with_cv(
                                page_bgr=page_bgr,
                                full_mask=full_mask,
                                ai_box=box,
                                base_padding_norm=base_padding_norm,
                            )
                        
                        if settings.panel_split and settings.ai_provider != "gemini":
                            page_h, page_w = page_bgr.shape[:2]
                            refined_px = norm_box_to_px(refined, page_w, page_h)
                            split_px_boxes = split_multi_panel_box(
                                full_mask=full_mask,
                                px=refined_px,
                                width=page_w,
                                height=page_h,
                                base_padding_norm=base_padding_norm,
                            )
                            if len(split_px_boxes) > 1:
                                for split_px in split_px_boxes:
                                    final_boxes.append(px_box_to_norm(split_px, page_w, page_h, template=refined))
                                continue
                        final_boxes.append(refined)

                    # Final dedup after refinement.
                    final_boxes = sanitize_boxes(
                        raw_boxes=final_boxes,
                        min_area_ratio=min_area_ratio,
                        max_area_ratio=max_area_ratio,
                        max_graphs_per_page=max_graphs_per_page,
                    )

            page_record: dict[str, Any] = {
                "page_number_1based": page_no,
                "num_detected_graphs": len(final_boxes),
                "crops": [],
            }

            if not final_boxes:
                manifest["pages"].append(page_record)
                print(f"  Page {page_no}: graphs=0")
                continue

            if settings.save_debug_boxes and page_bgr is not None:
                debug_name = f"page_{page_no:03d}_debug_boxes.png"
                save_debug_overlay(
                    page_bgr=page_bgr,
                    ai_boxes=ai_boxes,
                    final_boxes=final_boxes,
                    out_path=out_dir / debug_name,
                )
                page_record["debug_overlay"] = str(out_dir / debug_name)

            # For sidecar metadata, attempt AI->final matching by IoU.
            used_ai = set()
            matched_ai: list[dict[str, float | str] | None] = []
            for final in final_boxes:
                best_idx = None
                best_iou = 0.0
                for idx_ai, ai in enumerate(ai_boxes):
                    if idx_ai in used_ai:
                        continue
                    score = box_iou(final, ai)
                    if score > best_iou:
                        best_iou = score
                        best_idx = idx_ai
                if best_idx is not None and best_iou >= 0.05:
                    used_ai.add(best_idx)
                    matched_ai.append(ai_boxes[best_idx])
                else:
                    matched_ai.append(None)

            for graph_idx, final_box in enumerate(final_boxes, 1):
                rect = box_to_page_rect(final_box, page)
                if rect.width <= 1 or rect.height <= 1:
                    continue

                png_name = f"page_{page_no:03d}_graph_{graph_idx:02d}.png"
                png_path = out_dir / png_name
                crop_w, crop_h = save_crop_png(page, rect, png_path, dpi=settings.crop_dpi)

                ai_box = matched_ai[graph_idx - 1]
                crop_meta = {
                    "source_pdf": str(pdf_path),
                    "page_number_1based": page_no,
                    "graph_index_on_page": graph_idx,
                    "confidence": float(final_box["confidence"]),
                    "panel_label": _safe_str(final_box.get("panel_label"), ""),
                    "bbox_normalized_final": {
                        "x0": float(final_box["x0"]),
                        "y0": float(final_box["y0"]),
                        "x1": float(final_box["x1"]),
                        "y1": float(final_box["y1"]),
                    },
                    "bbox_normalized_ai": None,
                    "bbox_pdf_rect_points": {
                        "x0": rect.x0,
                        "y0": rect.y0,
                        "x1": rect.x1,
                        "y1": rect.y1,
                    },
                    "crop_image": str(png_path),
                    "crop_pixel_size": {"width": crop_w, "height": crop_h},
                    "notes": [
                        "final box includes CV refinement + anti-clipping expansion",
                        "anchor guardrails and edge-touch QA retries are applied",
                        "right boundary uses center-band density tightening",
                        "left side is intentionally padded more aggressively",
                    ],
                }
                if ai_box is not None:
                    crop_meta["bbox_normalized_ai"] = {
                        "x0": float(ai_box["x0"]),
                        "y0": float(ai_box["y0"]),
                        "x1": float(ai_box["x1"]),
                        "y1": float(ai_box["y1"]),
                        "confidence": float(ai_box["confidence"]),
                        "panel_label": _safe_str(ai_box.get("panel_label"), ""),
                        "y_axis_x": ai_box.get("y_axis_x"),
                        "x_axis_y": ai_box.get("x_axis_y"),
                        "left_peak_x": ai_box.get("left_peak_x"),
                    }

                sidecar_path = out_dir / f"{png_path.stem}.json"
                with open(sidecar_path, "w", encoding="utf-8") as f:
                    json.dump(crop_meta, f, indent=2)

                page_record["crops"].append(
                    {
                        "graph_index_on_page": graph_idx,
                        "confidence": float(final_box["confidence"]),
                        "panel_label": _safe_str(final_box.get("panel_label"), ""),
                        "crop_image": str(png_path),
                        "crop_json": str(sidecar_path),
                    }
                )
                manifest["total_crops"] += 1

            page_record["num_ai_boxes"] = len(ai_boxes)
            page_record["num_final_boxes"] = len(final_boxes)
            print(
                f"  Page {page_no}: ai_boxes={len(ai_boxes)} final_boxes={len(final_boxes)} "
                f"saved={len(page_record['crops'])}"
            )
            manifest["pages"].append(page_record)

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop PXRD graph regions from graph-page PDFs.")
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="Directory containing graph-page PDFs (default: graphs/).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write cropped graph images (default: graph_crops/).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Vision model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--vision-dpi",
        type=int,
        default=DEFAULT_VISION_DPI,
        help=f"DPI for page image sent to Vision (default: {DEFAULT_VISION_DPI}).",
    )
    parser.add_argument(
        "--crop-dpi",
        type=int,
        default=DEFAULT_CROP_DPI,
        help=f"DPI for output crop PNGs (default: {DEFAULT_CROP_DPI}).",
    )
    parser.add_argument(
        "--padding-norm",
        type=float,
        default=DEFAULT_BASE_PADDING_NORM,
        help=f"Base normalized padding around crop boxes before CV expansion (default: {DEFAULT_BASE_PADDING_NORM}).",
    )
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Skip API calls and output one full-page crop per page (debug mode).",
    )
    parser.add_argument(
        "--max-pdfs",
        type=int,
        default=0,
        help="Only process first N PDFs (0 means all).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Only process first N pages per PDF (0 means all).",
    )
    parser.add_argument(
        "--save-debug-boxes",
        action="store_true",
        help="Save page overlays with AI boxes (red) and final boxes (green).",
    )
    parser.add_argument(
        "--dual-pass",
        dest="dual_pass",
        action="store_true",
        help="Use two AI passes and merge detections for better recall.",
    )
    parser.add_argument(
        "--no-dual-pass",
        dest="dual_pass",
        action="store_false",
        help="Use single AI pass.",
    )
    parser.add_argument(
        "--consensus-passes",
        type=int,
        default=DEFAULT_CONSENSUS_PASSES,
        help=f"Run Vision detection N times and merge by consensus (default: {DEFAULT_CONSENSUS_PASSES}).",
    )
    parser.add_argument(
        "--panel-split",
        dest="panel_split",
        action="store_true",
        help="Split tall multi-panel graph boxes into separate panel crops.",
    )
    parser.add_argument(
        "--no-panel-split",
        dest="panel_split",
        action="store_false",
        help="Disable panel splitting and keep one crop per detected box.",
    )
    parser.set_defaults(dual_pass=DEFAULT_DUAL_PASS, panel_split=DEFAULT_ENABLE_PANEL_SPLIT)

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = PROJECT_ROOT / input_dir

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_pdfs = get_graph_pdfs(input_dir)
    if args.max_pdfs > 0:
        graph_pdfs = graph_pdfs[: args.max_pdfs]

    if not graph_pdfs:
        print(f"No PDFs found in {input_dir}")
        return

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not args.skip_vision and not api_key:
        print("Set OPENAI_API_KEY in .env, or run with --skip-vision")
        return

    client = None if args.skip_vision else OpenAI(api_key=api_key)
    max_pages = args.max_pages if args.max_pages > 0 else None

    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Model:  {args.model}")
    print(f"Dual pass: {args.dual_pass}")
    print(f"Consensus passes: {max(1, args.consensus_passes)}")
    print(f"Panel split: {bool(args.panel_split)}")
    if args.skip_vision:
        print("Mode:   skip-vision (full-page fallback crops)")

    total_crops = 0
    for idx, pdf_path in enumerate(graph_pdfs, 1):
        print(f"[{idx}/{len(graph_pdfs)}] {pdf_path.name}")
        manifest = process_pdf(
            pdf_path=pdf_path,
            output_root=output_dir,
            client=client,
            model=args.model,
            vision_dpi=args.vision_dpi,
            crop_dpi=args.crop_dpi,
            base_padding_norm=args.padding_norm,
            min_area_ratio=DEFAULT_MIN_AREA_RATIO,
            max_area_ratio=DEFAULT_MAX_AREA_RATIO,
            max_graphs_per_page=DEFAULT_MAX_GRAPHS_PER_PAGE,
            skip_vision=args.skip_vision,
            max_pages=max_pages,
            dual_pass=args.dual_pass,
            consensus_passes=max(1, args.consensus_passes),
            enable_panel_split=bool(args.panel_split),
            save_debug_boxes=_safe_bool(args.save_debug_boxes, False),
        )
        print(f"  Saved crops: {manifest['total_crops']}")
        total_crops += int(manifest.get("total_crops", 0))

    print(f"Done. Total crops saved: {total_crops}")


if __name__ == "__main__":
    main()
