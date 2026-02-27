from __future__ import annotations

import base64
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openai import OpenAI
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

from pxrd_types import DigitizedItem, PipelineSettings

AXIS_PROMPT = """You are extracting axis metadata from a PXRD plot image.
Return ONLY JSON with this schema:
{
  "plot_bbox_norm": {"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0},
  "x_axis": {"min": 0.0, "max": 0.0, "label": "2 theta", "unit": "deg"},
  "y_axis": {"min": 0.0, "max": 0.0, "label": "intensity", "unit": "a.u.", "scale_type": "linear"},
  "curves": [
    {"curve_index": 1, "label": "Cu-BDC nanosheets"},
    {"curve_index": 2, "label": "Cu-BDC bulk"}
  ]
}
Rules:
- plot_bbox_norm is the strict inner plotting area bounded exactly by the X and Y solid axis lines. Do NOT include axis numbers, tick marks outside the box, or labels in the bounding box.
- curves should list all identified curves (from top to bottom visually or left to right in the legend). Extract their exact label text from the legend in the graph.
- if uncertain, still provide best estimate.
- scale_type should be one of: linear, log, normalized.
- JSON only.
"""


@dataclass
class AxisMetadata:
    plot_bbox_norm: tuple[float, float, float, float]
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    y_scale: str = "linear"
    curve_names: list[dict[str, Any]] | None = None


_CLIENT_CACHE: dict[str, OpenAI] = {}


def _get_openai_client(api_key: str) -> OpenAI:
    if api_key not in _CLIENT_CACHE:
        _CLIENT_CACHE[api_key] = OpenAI(api_key=api_key)
    return _CLIENT_CACHE[api_key]


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\\s*", "", cleaned)
        cleaned = re.sub(r"\\s*```$", "", cleaned)
    if not cleaned.startswith("{"):
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return {}
        cleaned = match.group(0)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _normalize_bbox_norm(bbox: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, dict):
        return None
    x0 = _safe_float(bbox.get("x0"))
    y0 = _safe_float(bbox.get("y0"))
    x1 = _safe_float(bbox.get("x1"))
    y1 = _safe_float(bbox.get("y1"))
    if x0 is None or y0 is None or x1 is None or y1 is None:
        return None
    x0 = _clamp01(x0)
    y0 = _clamp01(y0)
    x1 = _clamp01(x1)
    y1 = _clamp01(y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _norm_to_px_bbox(bbox_norm: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(width - 2, int(round(bbox_norm[0] * (width - 1)))))
    y0 = max(0, min(height - 2, int(round(bbox_norm[1] * (height - 1)))))
    x1 = max(x0 + 1, min(width, int(round(bbox_norm[2] * width))))
    y1 = max(y0 + 1, min(height, int(round(bbox_norm[3] * height))))
    return x0, y0, x1, y1


def _px_to_norm_bbox(bbox_px: tuple[int, int, int, int], width: int, height: int) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox_px
    return (
        _clamp01(float(x0) / max(1.0, width - 1)),
        _clamp01(float(y0) / max(1.0, height - 1)),
        _clamp01(float(x1) / max(1.0, width)),
        _clamp01(float(y1) / max(1.0, height)),
    )


def _bbox_valid_px(bbox_px: tuple[int, int, int, int], width: int, height: int) -> bool:
    x0, y0, x1, y1 = bbox_px
    if x1 <= x0 or y1 <= y0:
        return False
    bw = x1 - x0
    bh = y1 - y0
    return bw >= max(24, int(0.2 * width)) and bh >= max(24, int(0.2 * height))


def _detect_axis_bbox_from_lines(
    image_bgr: np.ndarray,
    seed_bbox_norm: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    """Estimate the true plot box from long horizontal/vertical axis lines near a seed bbox."""
    h, w = image_bgr.shape[:2]
    sx0, sy0, sx1, sy1 = _norm_to_px_bbox(seed_bbox_norm, w, h)
    sw = max(1, sx1 - sx0)
    sh = max(1, sy1 - sy0)

    pad_x = int(round(0.12 * sw))
    pad_y = int(round(0.16 * sh))
    rx0 = max(0, sx0 - pad_x)
    ry0 = max(0, sy0 - pad_y)
    rx1 = min(w, sx1 + pad_x)
    ry1 = min(h, sy1 + pad_y)
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return None

    roi = image_bgr[ry0:ry1, rx0:rx1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        41,
        8,
    )

    roi_h, roi_w = bw.shape
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, roi_w // 10), 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, roi_h // 8)))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, horiz_kernel)
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vert_kernel)

    row_support = np.sum(horiz > 0, axis=1).astype(np.float32)
    col_support = np.sum(vert > 0, axis=0).astype(np.float32)
    if row_support.max(initial=0.0) < 0.35 * roi_w:
        return None
    if col_support.max(initial=0.0) < 0.35 * roi_h:
        return None

    y_seed = int(np.clip(sy1 - ry0, 0, roi_h - 1))
    x_seed = int(np.clip(sx0 - rx0, 0, roi_w - 1))
    y_lo = max(0, y_seed - int(0.24 * sh))
    y_hi = min(roi_h, y_seed + int(0.22 * sh))
    x_lo = max(0, x_seed - int(0.22 * sw))
    x_hi = min(roi_w, x_seed + int(0.24 * sw))
    if y_hi <= y_lo or x_hi <= x_lo:
        return None

    y_rel = int(y_lo + np.argmax(row_support[y_lo:y_hi]))
    x_rel = int(x_lo + np.argmax(col_support[x_lo:x_hi]))

    row_band = horiz[max(0, y_rel - 1):min(roi_h, y_rel + 2), :]
    row_pixels = np.where(np.any(row_band > 0, axis=0))[0]
    col_band = vert[:, max(0, x_rel - 1):min(roi_w, x_rel + 2)]
    col_pixels = np.where(np.any(col_band > 0, axis=1))[0]
    if row_pixels.size < max(30, int(0.3 * sw)) or col_pixels.size < max(30, int(0.3 * sh)):
        return None

    x0 = rx0 + int(round(x_rel))
    y1 = ry0 + int(round(y_rel))
    x1 = rx0 + int(np.percentile(row_pixels, 98))
    y0 = ry0 + int(np.percentile(col_pixels, 2))

    bbox_px = (max(0, x0 - 1), max(0, y0 - 1), min(w, x1 + 2), min(h, y1 + 2))
    if not _bbox_valid_px(bbox_px, w, h):
        return None
    return _px_to_norm_bbox(bbox_px, w, h)


def _fuse_plot_bbox_norm(
    image_bgr: np.ndarray,
    ai_bbox_norm: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    h, w = image_bgr.shape[:2]
    snapped = snap_plot_bbox_to_axes(image_bgr, ai_bbox_norm)
    cv_bbox = _detect_axis_bbox_from_lines(image_bgr, snapped)
    if cv_bbox is None:
        return snapped

    ai_px = _norm_to_px_bbox(snapped, w, h)
    cv_px = _norm_to_px_bbox(cv_bbox, w, h)
    ai_w = max(1, ai_px[2] - ai_px[0])
    ai_h = max(1, ai_px[3] - ai_px[1])
    cv_w = max(1, cv_px[2] - cv_px[0])
    cv_h = max(1, cv_px[3] - cv_px[1])

    # Reject geometric snaps that are too far from the AI seed.
    if not (0.5 * ai_w <= cv_w <= 1.6 * ai_w and 0.5 * ai_h <= cv_h <= 1.6 * ai_h):
        return snapped
    return cv_bbox


def snap_plot_bbox_to_axes(
    image_bgr: np.ndarray,
    ai_bbox_norm: tuple[float, float, float, float],
    margin_ratio: float = 0.05
) -> tuple[float, float, float, float]:
    """Snap AI bbox to nearby strong Hough lines. Conservative and fast fallback."""
    h, w = image_bgr.shape[:2]
    x0, y0, x1, y1 = _norm_to_px_bbox(ai_bbox_norm, w, h)
    
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # We only care about perfectly horizontal or vertical lines
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=max(50, w//6), maxLineGap=10)
    
    margin_x = int(w * margin_ratio)
    margin_y = int(h * margin_ratio)
    
    best_x0, best_y0, best_x1, best_y1 = x0, y0, x1, y1
    
    if lines is not None:
        v_lines = []
        h_lines = []
        for line in lines:
            lx1, ly1, lx2, ly2 = line[0]
            if abs(lx1 - lx2) < 5:
                v_lines.append((lx1 + lx2) // 2)
            if abs(ly1 - ly2) < 5:
                h_lines.append((ly1 + ly2) // 2)
                
        # Snap Left (x0)
        closest_left = [x for x in v_lines if abs(x - x0) <= margin_x]
        if closest_left:
            # pick the most solid line (most votes? just pick closest for now)
            best_x0 = min(closest_left, key=lambda x: abs(x - x0))
            
        # Snap Right (x1)
        closest_right = [x for x in v_lines if abs(x - x1) <= margin_x]
        if closest_right:
            best_x1 = min(closest_right, key=lambda x: abs(x - x1))
            
        # Snap Top (y0)
        closest_top = [y for y in h_lines if abs(y - y0) <= margin_y]
        if closest_top:
            best_y0 = min(closest_top, key=lambda y: abs(y - y0))
            
        # Snap Bottom (y1)
        closest_bottom = [y for y in h_lines if abs(y - y1) <= margin_y]
        if closest_bottom:
            best_y1 = min(closest_bottom, key=lambda y: abs(y - y1))
            
    if best_x1 - best_x0 < max(20, int(0.2 * w)) or best_y1 - best_y0 < max(20, int(0.2 * h)):
        return ai_bbox_norm

    return _px_to_norm_bbox((best_x0, best_y0, best_x1, best_y1), w, h)

def _heuristic_plot_bbox_norm(image_bgr: np.ndarray) -> tuple[float, float, float, float]:
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_rect = None
    best_score = -1.0
    for cnt in contours:
        x, y, ww, hh = cv2.boundingRect(cnt)
        if ww < 0.25 * w or hh < 0.2 * h:
            continue
        area_ratio = (ww * hh) / float(max(1, w * h))
        if area_ratio < 0.08 or area_ratio > 0.96:
            continue
        cx = x + ww / 2.0
        cy = y + hh / 2.0
        center_penalty = abs(cx - w / 2.0) / max(1.0, w) + abs(cy - h / 2.0) / max(1.0, h)
        score = area_ratio - 0.4 * center_penalty
        if score > best_score:
            best_score = score
            best_rect = (x, y, x + ww, y + hh)

    if best_rect is None:
        pad_x = int(0.06 * w)
        pad_y = int(0.08 * h)
        best_rect = (pad_x, pad_y, w - pad_x, h - pad_y)

    x0, y0, x1, y1 = best_rect
    return (
        _clamp01(x0 / max(1.0, w - 1)),
        _clamp01(y0 / max(1.0, h - 1)),
        _clamp01(x1 / max(1.0, w)),
        _clamp01(y1 / max(1.0, h)),
    )


def _image_to_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


from google import genai
from google.genai import types

def _robust_center(values: list[float]) -> float | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad <= 1e-9:
        return med
    keep = arr[np.abs(arr - med) <= 2.8 * mad]
    if keep.size == 0:
        keep = arr
    return float(np.median(keep))


def _request_axis_metadata_once(
    graph_png: Path,
    settings: PipelineSettings,
) -> AxisMetadata | None:
    image_b64 = _image_to_b64(graph_png)
    retries = 2
    
    for attempt in range(retries + 1):
        try:
            if settings.ai_provider == "gemini":
                api_key = (settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
                if not api_key:
                    return None
                client = genai.Client(api_key=api_key)
                image_bytes = base64.b64decode(image_b64)
                
                resp = client.models.generate_content(
                    model=settings.gemini_model,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                        AXIS_PROMPT
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0
                    )
                )
                text = resp.text
            else:
                api_key = (settings.openai_api_key or os.getenv("OPENAI_API_KEY", "")).strip()
                if not api_key:
                    return None
                client = _get_openai_client(api_key)
                resp = client.chat.completions.create(
                    model=settings.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": AXIS_PROMPT},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                            ],
                        }
                    ],
                    response_format={"type": "json_object"},
                    max_completion_tokens=1000,
                    temperature=0.0
                )
                text = resp.choices[0].message.content if resp.choices else ""
                
            payload = _extract_json_object(text or "")

            plot_bbox = _normalize_bbox_norm(payload.get("plot_bbox_norm"))
            x_axis = payload.get("x_axis") if isinstance(payload.get("x_axis"), dict) else {}
            y_axis = payload.get("y_axis") if isinstance(payload.get("y_axis"), dict) else {}

            x_min = _safe_float(x_axis.get("min"))
            x_max = _safe_float(x_axis.get("max"))
            y_min = _safe_float(y_axis.get("min"))
            y_max = _safe_float(y_axis.get("max"))
            
            curves_raw = payload.get("curves", [])
            curves_list = curves_raw if isinstance(curves_raw, list) else []

            if plot_bbox is None or x_min is None or x_max is None or y_min is None or y_max is None:
                continue
            if x_min == x_max or y_min == y_max:
                continue

            y_scale = str(y_axis.get("scale_type", "linear")).strip().lower() or "linear"
            if y_scale not in {"linear", "log", "normalized"}:
                y_scale = "linear"
                
            image_bgr = cv2.imread(str(graph_png), cv2.IMREAD_COLOR)
            if image_bgr is not None:
                plot_bbox = _fuse_plot_bbox_norm(image_bgr, plot_bbox)

            return AxisMetadata(
                plot_bbox_norm=plot_bbox,
                x_min=min(x_min, x_max),
                x_max=max(x_min, x_max),
                y_min=min(y_min, y_max),
                y_max=max(y_min, y_max),
                y_scale=y_scale,
                curve_names=curves_list,
            )
        except Exception as e:
            print(f"  Axis AI error (attempt {attempt}): {e}")
            if attempt >= retries:
                break
            time.sleep(2**attempt)
    return None


def _request_axis_metadata_from_ai(
    graph_png: Path,
    settings: PipelineSettings,
) -> AxisMetadata | None:
    passes = max(1, int(getattr(settings, "consensus_passes", 1) or 1))
    passes = min(passes, 4)
    candidates: list[AxisMetadata] = []
    for _ in range(passes):
        axis = _request_axis_metadata_once(graph_png, settings)
        if axis is not None:
            candidates.append(axis)

    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    bx0 = _robust_center([a.plot_bbox_norm[0] for a in candidates])
    by0 = _robust_center([a.plot_bbox_norm[1] for a in candidates])
    bx1 = _robust_center([a.plot_bbox_norm[2] for a in candidates])
    by1 = _robust_center([a.plot_bbox_norm[3] for a in candidates])
    x_min = _robust_center([a.x_min for a in candidates])
    x_max = _robust_center([a.x_max for a in candidates])
    y_min = _robust_center([a.y_min for a in candidates])
    y_max = _robust_center([a.y_max for a in candidates])
    if None in {bx0, by0, bx1, by1, x_min, x_max, y_min, y_max}:
        return candidates[0]

    bbox = _normalize_bbox_norm({"x0": bx0, "y0": by0, "x1": bx1, "y1": by1})
    if bbox is None:
        bbox = candidates[0].plot_bbox_norm

    scales = [a.y_scale for a in candidates if a.y_scale in {"linear", "log", "normalized"}]
    y_scale = Counter(scales).most_common(1)[0][0] if scales else "linear"
    curve_names = max(candidates, key=lambda a: len(a.curve_names or [])).curve_names

    return AxisMetadata(
        plot_bbox_norm=bbox,
        x_min=min(float(x_min), float(x_max)),
        x_max=max(float(x_min), float(x_max)),
        y_min=min(float(y_min), float(y_max)),
        y_max=max(float(y_min), float(y_max)),
        y_scale=y_scale,
        curve_names=curve_names,
    )

def _build_curve_mask(plot_bgr: np.ndarray) -> np.ndarray:
    h, w = plot_bgr.shape[:2]
    gray = cv2.cvtColor(plot_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(plot_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    gray_dn = cv2.GaussianBlur(gray, (3, 3), 0)
    gray_dn = cv2.medianBlur(gray_dn, 3)

    adaptive = cv2.adaptiveThreshold(
        gray_dn,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8,
    ) > 0
    # Keep threshold conservative: avoid swallowing light background as "dark".
    dark_thr = float(np.percentile(gray_dn, 20))
    dark_thr = min(180.0, max(40.0, dark_thr))
    dark_mask = gray_dn <= dark_thr
    sat_thr = float(np.percentile(sat, 72))
    color_mask = (sat >= max(28.0, sat_thr)) & (val <= 248)
    bh_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(5, w // 120), max(5, h // 120))
    )
    blackhat = cv2.morphologyEx(gray_dn, cv2.MORPH_BLACKHAT, bh_kernel)
    bh_thr = float(np.percentile(blackhat, 90))
    blackhat_mask = blackhat >= max(4.0, bh_thr)

    mask = (adaptive | dark_mask | color_mask | blackhat_mask).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(7, w // 80), 3)),
        iterations=1,
    )

    # Remove long border-like axis lines (common source of false curve extraction).
    line_src = (mask * 255).astype(np.uint8)
    h_lines = cv2.morphologyEx(
        line_src,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 8), 1)),
    ) > 0
    v_lines = cv2.morphologyEx(
        line_src,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 8))),
    ) > 0
    border = np.zeros_like(mask, dtype=bool)
    bx = max(2, w // 12)
    by = max(2, h // 12)
    border[:by, :] = True
    border[h - by:, :] = True
    border[:, :bx] = True
    border[:, w - bx:] = True
    remove = (h_lines | v_lines) & border
    mask[remove] = 0

    # Remove tiny isolated speckles while preserving elongated line fragments.
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    min_area = max(6, int(0.000012 * h * w))
    long_w = max(10, w // 90)
    long_h = max(10, h // 90)
    for idx in range(1, n_labels):
        x, y, ww, hh, area = stats[idx].tolist()
        if area >= min_area or ww >= long_w or hh >= long_h:
            cleaned[labels == idx] = 1
    return cleaned


def _extract_curve_masks_from_plot(plot_bgr: np.ndarray, hint_count: int | None = None) -> list[np.ndarray]:
    h, w = plot_bgr.shape[:2]
    base = _build_curve_mask(plot_bgr)
    if int(base.sum()) < max(40, int(0.00015 * h * w)):
        return []

    connected = cv2.morphologyEx(
        base,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(13, w // 35), 3)),
        iterations=1,
    )
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(connected.astype(np.uint8), connectivity=8)

    infos: list[dict[str, Any]] = []
    for idx in range(1, n_labels):
        x, y, ww, hh, area = stats[idx].tolist()
        if area < max(40, int(0.0002 * h * w)):
            continue
        width_ratio = ww / float(max(1, w))
        if width_ratio < 0.22:
            continue
        comp = np.zeros((h, w), dtype=np.uint8)
        comp[labels == idx] = 1
        # Intersect with base to avoid over-thick blobs from aggressive close.
        comp = ((comp > 0) & (base > 0)).astype(np.uint8)
        if int(comp.sum()) < max(35, int(0.00012 * h * w)):
            continue
        infos.append(
            {
                "mask": comp,
                "x0": x,
                "y0": y,
                "x1": x + ww,
                "y1": y + hh,
                "w": ww,
                "h": hh,
                "area": int(comp.sum()),
                "y_center": y + hh / 2.0,
            }
        )

    if not infos:
        return [base]

    infos.sort(key=lambda d: d["area"], reverse=True)
    if len(infos) == 1:
        return [infos[0]["mask"]]

    dominant = infos[0]
    second_area = infos[1]["area"]
    if dominant["w"] >= int(0.7 * w) and dominant["area"] >= int(2.2 * max(1, second_area)):
        return [dominant["mask"]]

    usable = [d for d in infos if d["w"] >= int(0.34 * w)]
    if not usable:
        usable = [infos[0]]

    usable = sorted(usable, key=lambda d: d["y_center"])
    target = min(len(usable), 6)
    if hint_count is not None and hint_count == 1:
        target = 1
    return [d["mask"] for d in usable[:target]]

def _subpixel_refinement(image_bgr: np.ndarray, x_dense: np.ndarray, y_dense: np.ndarray) -> np.ndarray:
    """Subpixel refinement of the y-coordinates using a local parabolic fit on the intensity profile."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    
    y_refined = y_dense.copy()
    
    for i in range(x_dense.size):
        x = int(round(x_dense[i]))
        y_center = int(round(y_dense[i]))
        
        if x < 0 or x >= w or y_center < 1 or y_center >= h - 1:
            continue
            
        # Extract a small vertical profile
        window = 3 
        y_start = max(0, y_center - window)
        y_end = min(h, y_center + window + 1)
        
        profile = gray[y_start:y_end, x]
        
        # We want to find the MINIMUM intensity (darkest pixel) representing the curve
        # Sub-pixel min finding with parabola fitting: y = a*x^2 + b*x + c
        if profile.size >= 3:
            min_idx = np.argmin(profile)
            if 0 < min_idx < profile.size - 1:
                y1, y2, y3 = float(profile[min_idx-1]), float(profile[min_idx]), float(profile[min_idx+1])
                # Parabolic interpolation formula
                denom = (y1 - 2.0*y2 + y3)
                if denom > 0: # Ensure it's a minimum
                    offset = 0.5 * (y1 - y3) / denom
                    # Make sure offset is within [-0.5, 0.5]
                    offset = np.clip(offset, -0.5, 0.5)
                    y_refined[i] = y_start + min_idx + offset
                    
    return y_refined


def _column_candidates(mask: np.ndarray, gray: np.ndarray) -> dict[int, list[int]]:
    h, w = mask.shape
    candidates: dict[int, list[int]] = {}
    min_run = max(2, h // 450)
    for x in range(w):
        ys = np.where(mask[:, x] > 0)[0]
        if ys.size == 0:
            continue
        split_idx = np.where(np.diff(ys) > 1)[0]
        start_idx = np.r_[0, split_idx + 1]
        end_idx = np.r_[split_idx, ys.size - 1]
        col_candidates: list[int] = []
        total_segments = int(start_idx.size)
        for si, ei in zip(start_idx, end_idx):
            seg = ys[si:ei + 1]
            if seg.size == 0:
                continue
            if seg.size < min_run and total_segments > 1:
                continue
            seg_vals = gray[seg, x]
            y_pick = int(seg[int(np.argmin(seg_vals))])
            # Short segments must have enough local contrast to be trusted.
            if seg.size <= (min_run + 1):
                y0 = max(0, y_pick - 6)
                y1 = min(h, y_pick + 7)
                local = gray[y0:y1, x]
                if local.size > 0:
                    local_med = float(np.median(local))
                    if float(gray[y_pick, x]) > (local_med - 3.0):
                        continue
            col_candidates.append(y_pick)
        col_candidates = sorted(set(col_candidates))
        if col_candidates:
            candidates[x] = col_candidates[:12]
    return candidates


def _smooth_trace_y(y_dense: np.ndarray) -> np.ndarray:
    out = y_dense.astype(np.float64, copy=True)
    n = int(out.size)
    if n < 9:
        return out.astype(np.float32)
    w = max(7, int(round(0.03 * n)))
    if w % 2 == 0:
        w += 1
    med = (
        pd.Series(out)
        .rolling(window=w, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=np.float64)
    )
    resid = out - med
    mad = float(np.median(np.abs(resid))) + 1e-9
    outlier = np.abs(resid) > (4.0 * mad)
    if np.any(outlier):
        out[outlier] = med[outlier]
    if n >= 11:
        w2 = max(9, int(round(0.05 * n)))
        if w2 % 2 == 0:
            w2 += 1
        w2 = min(w2, n if n % 2 == 1 else n - 1)
        if w2 >= 5:
            out = savgol_filter(out, window_length=w2, polyorder=2, mode="interp")
    return out.astype(np.float32)


def _viterbi_trace(mask: np.ndarray, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    h, w = mask.shape
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cands = _column_candidates(mask, gray)
    cols = sorted(cands.keys())
    if len(cols) < max(20, int(0.18 * w)):
        return None

    history: list[dict[str, Any]] = []
    first_col = cols[0]
    ys0 = np.asarray(cands[first_col], dtype=np.float32)
    if ys0.size == 0:
        return None
    init_cost = (gray[np.clip(ys0.astype(int), 0, h - 1), first_col].astype(np.float32) / 255.0) * 0.6
    history.append({"x": first_col, "y": ys0, "cost": init_cost, "prev": np.full(ys0.shape, -1, dtype=np.int32)})

    for col in cols[1:]:
        ys = np.asarray(cands[col], dtype=np.float32)
        prev = history[-1]
        prev_col = int(prev["x"])
        prev_y = prev["y"]
        prev_cost = prev["cost"]
        if ys.size == 0 or prev_y.size == 0:
            continue

        dx = max(1.0, float(col - prev_col))
        dy = np.abs(ys[:, None] - prev_y[None, :])
        trans_cost = (0.65 * dy) + (0.028 * (dy ** 2) / dx)
        trans_cost += np.where(dy > (7.0 + 1.8 * dx), (dy - (7.0 + 1.8 * dx)) * 1.6, 0.0)
        trans_cost += max(0.0, dx - 1.0) * 1.4

        dark_cost = (gray[np.clip(ys.astype(int), 0, h - 1), col].astype(np.float32) / 255.0)[:, None] * 0.9
        total = trans_cost + dark_cost + prev_cost[None, :]
        prev_idx = np.argmin(total, axis=1).astype(np.int32)
        cost = total[np.arange(ys.size), prev_idx]
        history.append({"x": col, "y": ys, "cost": cost, "prev": prev_idx})

    if not history:
        return None

    end = history[-1]
    if end["y"].size == 0:
        return None
    idx = int(np.argmin(end["cost"]))

    path_x: list[int] = []
    path_y: list[float] = []
    for node in reversed(history):
        ys = node["y"]
        if ys.size == 0:
            continue
        idx = int(np.clip(idx, 0, ys.size - 1))
        path_x.append(int(node["x"]))
        path_y.append(float(ys[idx]))
        prev_idx = node["prev"]
        idx = int(prev_idx[idx]) if prev_idx[idx] >= 0 else 0

    if len(path_x) < max(12, int(0.16 * w)):
        return None

    path_x = path_x[::-1]
    path_y = path_y[::-1]
    x_unique = np.asarray(path_x, dtype=np.float32)
    y_unique = np.asarray(path_y, dtype=np.float32)
    x_min = int(x_unique.min())
    x_max = int(x_unique.max())
    if x_max - x_min < max(12, int(0.25 * w)):
        return None

    x_dense = np.arange(x_min, x_max + 1, dtype=np.float32)
    y_dense = np.interp(x_dense, x_unique, y_unique).astype(np.float32)

    support = 0
    for xv, yv in zip(x_dense.astype(int), y_dense):
        yi = int(round(float(yv)))
        y0 = max(0, yi - 2)
        y1 = min(h, yi + 3)
        if y1 <= y0:
            continue
        if np.any(mask[y0:y1, np.clip(xv, 0, w - 1)] > 0):
            support += 1
    support_ratio = support / float(max(1, x_dense.size))
    if support_ratio < 0.32:
        return None

    total_span = float(max(1, x_max - x_min + 1))
    observed = float(len(set(path_x)))
    gap_ratio = 1.0 - (observed / total_span)
    gap_ratio = min(1.0, max(0.0, gap_ratio + (1.0 - support_ratio) * 0.35))
    y_dense = _subpixel_refinement(image_bgr, x_dense, y_dense)
    y_dense = _smooth_trace_y(y_dense)
    return x_dense, y_dense, gap_ratio


def _track_curve_points(mask: np.ndarray, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    mask_u8 = (mask > 0).astype(np.uint8)
    if mask_u8.sum() < 20:
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel, iterations=1)
    clean = cv2.morphologyEx(
        clean,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)),
        iterations=1,
    )
    if clean.sum() < 20:
        return None

    dp_result = _viterbi_trace(clean, image_bgr)
    if dp_result is None:
        return None
    return dp_result


def extract_curves_from_plot(plot_bgr: np.ndarray, curve_hint_count: int | None = None) -> list[tuple[np.ndarray, np.ndarray, float]]:
    masks = _extract_curve_masks_from_plot(plot_bgr, hint_count=curve_hint_count)
    curves: list[tuple[np.ndarray, np.ndarray, float]] = []
    for cm in masks:
        tracked = _track_curve_points(cm, plot_bgr)
        if tracked is None:
            continue
        curves.append(tracked)

    # Dedup nearly identical tracks and drop short/noisy tracks.
    h, w = plot_bgr.shape[:2]
    filtered: list[tuple[np.ndarray, np.ndarray, float]] = []
    for x_arr, y_arr, gap_ratio in sorted(curves, key=lambda pair: pair[0].size, reverse=True):
        x_span = float(x_arr.max() - x_arr.min()) if x_arr.size > 1 else 0.0
        if x_span < max(15.0, 0.3 * w):
            continue
        if gap_ratio > 0.45:
            continue

        keep = True
        for ex_x, ex_y, _ in filtered:
            x0 = max(float(x_arr.min()), float(ex_x.min()))
            x1 = min(float(x_arr.max()), float(ex_x.max()))
            if x1 - x0 < 10:
                continue
            xs = np.linspace(x0, x1, 80, dtype=np.float32)
            y_a = np.interp(xs, x_arr, y_arr)
            y_b = np.interp(xs, ex_x, ex_y)
            dist = float(np.mean(np.abs(y_a - y_b)))
            if dist < max(5.0, 0.045 * h):
                keep = False
                break
        if keep:
            filtered.append((x_arr, y_arr, gap_ratio))

    if not filtered:
        return []

    # If one curve dominates area/coverage, keep only it to avoid one-curve over-splitting.
    if len(filtered) > 1:
        dominant = max(filtered, key=lambda item: item[0].size)
        dominant_len = dominant[0].size
        second_len = sorted([c[0].size for c in filtered], reverse=True)[1]
        if dominant_len >= 1.8 * max(1, second_len):
            filtered = [dominant]

    return filtered[:12]


def pixel_to_data_coordinates(
    x_px: np.ndarray,
    y_px: np.ndarray,
    plot_bbox_px: tuple[int, int, int, int],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    y_scale: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = plot_bbox_px
    x_span = max(1.0, float(x1 - x0))
    y_span = max(1.0, float(y1 - y0))

    fx = (x_px.astype(np.float64) - float(x0)) / x_span
    fy = (y_px.astype(np.float64) - float(y0)) / y_span
    fx = np.clip(fx, 0.0, 1.0)
    fy = np.clip(fy, 0.0, 1.0)

    x_min, x_max = x_range
    y_min, y_max = y_range

    two_theta = x_min + fx * (x_max - x_min)

    if y_scale == "log" and y_min > 0 and y_max > 0:
        log_min = np.log10(y_min)
        log_max = np.log10(y_max)
        intensity = 10 ** (log_max - fy * (log_max - log_min))
    else:
        intensity = y_max - fy * (y_max - y_min)

    return two_theta.astype(np.float64), intensity.astype(np.float64)


def _despike_signal(values: np.ndarray) -> np.ndarray:
    """Suppress narrow impulse spikes from extraction noise before smoothing."""
    arr = values.astype(np.float64, copy=True)
    n = int(arr.size)
    if n < 9:
        return arr
    w = max(7, int(round(0.025 * n)))
    if w % 2 == 0:
        w += 1
    for _ in range(2):
        med = (
            pd.Series(arr)
            .rolling(window=w, center=True, min_periods=1)
            .median()
            .to_numpy(dtype=np.float64)
        )
        resid = arr - med
        mad = float(np.median(np.abs(resid))) + 1e-9
        threshold = 4.6 * mad
        outlier = np.abs(resid) > threshold
        if np.any(outlier):
            arr[outlier] = med[outlier]
    return arr


def _smooth_intensity(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    cleaned = _despike_signal(values)
    smooth = _safe_savgol(cleaned, window, polyorder)
    n = int(smooth.size)
    if n >= 60:
        sigma = min(2.2, max(0.7, n / 420.0))
        smooth = gaussian_filter1d(smooth, sigma=sigma)
    return smooth.astype(np.float64)


def _safe_savgol(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    n = int(values.size)
    if n < 5:
        return values.astype(np.float64)

    w = min(window, n if n % 2 == 1 else n - 1)
    w = max(5, w)
    if w % 2 == 0:
        w -= 1
    p = min(polyorder, w - 2)
    p = max(1, p)

    try:
        return savgol_filter(values, window_length=w, polyorder=p, mode="interp").astype(np.float64)
    except Exception:
        return values.astype(np.float64)


def _baseline_correct(values: np.ndarray) -> np.ndarray:
    n = int(values.size)
    if n < 7:
        return np.clip(values, 0, None).astype(np.float64)
    w = max(9, int(round(0.06 * n)))
    if w % 2 == 0:
        w += 1
    baseline = (
        pd.Series(values)
        .rolling(window=w, center=True, min_periods=1)
        .quantile(0.08)
        .to_numpy(dtype=np.float64)
    )
    baseline = gaussian_filter1d(baseline, sigma=max(1.0, w / 12.0))
    corrected = values - baseline
    return np.clip(corrected, 0, None).astype(np.float64)


def _curves_to_dataframe(
    curves_px: list[tuple[int, np.ndarray, np.ndarray]],
    axis: AxisMetadata,
    plot_bbox_px: tuple[int, int, int, int],
    settings: PipelineSettings,
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for curve_id, x_local, y_local in curves_px:
        x_abs = x_local + float(plot_bbox_px[0])
        y_abs = y_local + float(plot_bbox_px[1])

        tt, raw = pixel_to_data_coordinates(
            x_abs,
            y_abs,
            plot_bbox_px=plot_bbox_px,
            x_range=(axis.x_min, axis.x_max),
            y_range=(axis.y_min, axis.y_max),
            y_scale=axis.y_scale,
        )

        smooth = _smooth_intensity(raw, settings.savgol_window, settings.savgol_polyorder)
        baseline = _baseline_correct(smooth) if settings.baseline_correction else smooth

        label_name = f"curve {int(curve_id)}"
        if getattr(axis, "curve_names", None):
            # Try to match by index intuitively
            for name_obj in axis.curve_names:
                if isinstance(name_obj, dict) and name_obj.get("curve_index") == curve_id:
                    label_name = name_obj.get("label", label_name)
                    break 

        for idx in range(tt.size):
            rows.append(
                {
                    "curve_id": curve_id,
                    "curve_label": label_name,
                    "two_theta": float(tt[idx]),
                    "intensity_raw": float(raw[idx]),
                    "intensity_smooth": float(smooth[idx]),
                    "intensity_baseline_corrected": float(baseline[idx]),
                    "x_pixel": float(x_abs[idx]),
                    "y_pixel": float(y_abs[idx]),
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["curve_id", "two_theta"]).reset_index(drop=True)
    return df


def curves_to_dataframe(
    curves_px: list[tuple[int, np.ndarray, np.ndarray]],
    axis: AxisMetadata,
    plot_bbox_px: tuple[int, int, int, int],
    settings: PipelineSettings,
) -> pd.DataFrame:
    return _curves_to_dataframe(curves_px, axis, plot_bbox_px, settings)


def _save_qa_overlay(
    image_bgr: np.ndarray,
    plot_bbox_px: tuple[int, int, int, int],
    curves_px: list[tuple[int, np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    overlay = image_bgr.copy()
    x0, y0, x1, y1 = plot_bbox_px
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (40, 220, 40), 2)

    palette = [
        (255, 80, 80),
        (80, 180, 255),
        (120, 220, 120),
        (255, 180, 80),
        (220, 120, 255),
        (255, 255, 80),
    ]

    for curve_id, x_local, y_local in curves_px:
        color = palette[(curve_id - 1) % len(palette)]
        for xv, yv in zip(x_local.astype(int), y_local.astype(int)):
            cv2.circle(overlay, (int(xv + x0), int(yv + y0)), 1, color, -1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def _safe_curve_label(value: Any, fallback: str) -> str:
    if value is None:
        return fallback
    if pd.isna(value):
        return fallback
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return fallback
    return text


def _select_replot_intensity_column(df_part: pd.DataFrame) -> str:
    # Reconstruction plot should resemble the source chart by default.
    # Baseline-corrected series is for peak analysis QA, not visual reconstruction.
    for col in ("intensity_smooth", "intensity_raw", "intensity_baseline_corrected"):
        if col in df_part.columns:
            return col
    numeric = [c for c in df_part.columns if pd.api.types.is_numeric_dtype(df_part[c])]
    if not numeric:
        raise ValueError("No numeric intensity column available for replot")
    return numeric[0]


def replot_from_csv(
    csv_path: Path,
    replots_dir: Path,
    title: str,
    axis_x_range: tuple[float, float] | None = None,
    axis_y_range: tuple[float, float] | None = None,
) -> list[Path]:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV is empty: {csv_path}")

    out_pngs = []
    
    for curve_id, part in df.groupby("curve_id"):
        default_label = f"curve_{int(curve_id)}"
        label = _safe_curve_label(part["curve_label"].iloc[0], default_label) if "curve_label" in part.columns else default_label
        safe_label = re.sub(r'[^a-zA-Z0-9_-]', '_', str(label))
        y_col = _select_replot_intensity_column(part)
        
        fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=180)
        ax.plot(part["two_theta"], part[y_col], lw=1.3, label=str(label), color='tab:blue')

        ax.set_xlabel("2-Theta")
        ax.set_ylabel("Intensity")
        ax.set_title(f"{title} - {label}")
        if axis_x_range is not None:
            x0, x1 = float(axis_x_range[0]), float(axis_x_range[1])
            if np.isfinite(x0) and np.isfinite(x1) and x1 > x0:
                ax.set_xlim(x0, x1)
        if axis_y_range is not None:
            y0, y1 = float(axis_y_range[0]), float(axis_y_range[1])
            if np.isfinite(y0) and np.isfinite(y1) and y1 > y0:
                ax.set_ylim(y0, y1)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        ax.grid(alpha=0.22, linestyle="--")
        fig.tight_layout()

        out_png = replots_dir / f"{title}_replot_{int(curve_id)}_{safe_label}.png"
        out_pngs.append(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png)
        plt.close(fig)
        
    return out_pngs


def digitize_graph_image(
    graph_png: Path,
    meta_json: Path,
    settings: PipelineSettings,
    manual_axis_override: dict[str, float] | None = None,
) -> DigitizedItem:
    item_id = meta_json.stem
    graph_png = Path(graph_png)
    meta_json = Path(meta_json)

    out = DigitizedItem(
        item_id=item_id,
        graph_png=str(graph_png),
        meta_json=str(meta_json),
        status="running",
    )
    style_hint: str | None = None
    
    # Optional: Read crop meta to extract any hints if passed down.
    try:
        with open(meta_json, "r") as f:
            crop_meta = json.load(f)
            style_raw = crop_meta.get("style")
            style_hint = str(style_raw).strip().lower() if style_raw is not None else None
            out.style = style_hint or "single"
    except Exception:
        out.style = "single"

    image_bgr = cv2.imread(str(graph_png), cv2.IMREAD_COLOR)
    if image_bgr is None:
        out.status = "failed"
        out.error = "Failed to read crop image"
        return out

    h, w = image_bgr.shape[:2]
    axis = _request_axis_metadata_from_ai(graph_png, settings)
    axis_source = "ai" if axis is not None else "none"

    if axis is None:
        bbox_norm = _heuristic_plot_bbox_norm(image_bgr)
        axis = AxisMetadata(
            plot_bbox_norm=bbox_norm,
            x_min=0.0,
            x_max=1.0,
            y_min=0.0,
            y_max=1.0,
            y_scale="linear",
            curve_names=None,
        )

    if manual_axis_override:
        x_min = _safe_float(manual_axis_override.get("x_min"))
        x_max = _safe_float(manual_axis_override.get("x_max"))
        y_min = _safe_float(manual_axis_override.get("y_min"))
        y_max = _safe_float(manual_axis_override.get("y_max"))
        if x_min is None or x_max is None or y_min is None or y_max is None or x_min == x_max or y_min == y_max:
            out.status = "failed"
            out.error = "Invalid manual axis override"
            return out
        axis = AxisMetadata(
            plot_bbox_norm=axis.plot_bbox_norm,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            y_scale="linear",
            curve_names=axis.curve_names,
        )
        axis_source = "manual"
    else:
        if axis_source == "none":
            out.status = "failed"
            out.manual_required = False
            out.error = "Axis metadata not detected"
            return out

    plot_bbox_px = _norm_to_px_bbox(axis.plot_bbox_norm, w, h)
    x0, y0, x1, y1 = plot_bbox_px
    plot_bgr = image_bgr[y0:y1, x0:x1]
    if plot_bgr.size == 0:
        out.status = "failed"
        out.error = "Invalid plot bounding box"
        return out

    curve_count_hint: int | None = None
    if style_hint == "single":
        curve_count_hint = 1
    elif style_hint in {"stacked", "multi", "multiple"} and axis.curve_names:
        curve_count_hint = min(len(axis.curve_names), 6)
    elif axis.curve_names:
        # Ignore large AI curve counts unless style explicitly says multi.
        guessed = int(len(axis.curve_names))
        if 1 <= guessed <= 3:
            curve_count_hint = guessed

    curves_local = extract_curves_from_plot(plot_bgr, curve_hint_count=curve_count_hint)
    if not curves_local:
        out.status = "failed"
        out.error = "No curve extracted from plot"
        return out

    curves_px: list[tuple[int, np.ndarray, np.ndarray]] = []
    gap_ratios: list[float] = []
    for idx, (x_local, y_local, gap_ratio) in enumerate(curves_local, 1):
        curves_px.append((idx, x_local, y_local))
        gap_ratios.append(gap_ratio)

    df = _curves_to_dataframe(curves_px, axis, plot_bbox_px, settings)
    if df.empty:
        out.status = "failed"
        out.error = "Digitized dataframe is empty"
        return out

    workspace = meta_json.parents[2]
    pdf_stem = meta_json.parent.name
    digitized_dir = workspace / "digitized_data" / pdf_stem
    replots_dir = workspace / "replots" / pdf_stem
    qa_dir = workspace / "qa" / pdf_stem
    digitized_dir.mkdir(parents=True, exist_ok=True)
    replots_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    csv_path = digitized_dir / f"{graph_png.stem}_digitized.csv"
    df.to_csv(csv_path, index=False)
    out.csv_path = str(csv_path)

    out_pngs = replot_from_csv(
        csv_path,
        replots_dir,
        title=graph_png.stem,
        axis_x_range=(axis.x_min, axis.x_max),
        axis_y_range=(axis.y_min, axis.y_max),
    )
    out.replot_paths = [str(p) for p in out_pngs]

    qa_overlay_path = qa_dir / f"{graph_png.stem}_qa_overlay.png"
    _save_qa_overlay(image_bgr, plot_bbox_px, curves_px, qa_overlay_path)
    out.qa_overlay_path = str(qa_overlay_path)

    out.curve_count = int(df["curve_id"].nunique())
    out.axis_source = axis_source
    out.axis_x_min = axis.x_min
    out.axis_x_max = axis.x_max
    out.axis_y_min = axis.y_min
    out.axis_y_max = axis.y_max
    out.qc_gap_ratio = max(gap_ratios) if gap_ratios else 0.0
    out.manual_required = False
    out.status = "success"
    return out
