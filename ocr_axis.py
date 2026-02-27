import cv2
import numpy as np
import pytesseract
import re
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass
from sklearn.linear_model import RANSACRegressor

@dataclass
class AxisCalibration:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    x_inliers: int
    y_inliers: int
    plot_bbox_px: Tuple[int, int, int, int] # x0, y0, x1, y1

def _preprocess_for_ocr(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Resize to make text larger for tesseract
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    # Thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Dilate slightly to connect broken parts
    kernel = np.ones((2,2), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=1)
    # Invert back to black text on white background
    thresh = cv2.bitwise_not(thresh)
    return thresh

def _clean_ocr_text(text: str) -> Optional[float]:
    # Remove all whitespace and invalid chars
    cleaned = re.sub(r'[^0-9\.\-]', '', text.strip())
    if not cleaned:
        return None
    try:
        # Avoid things with multiple dots
        if cleaned.count('.') > 1:
            return None
        return float(cleaned)
    except Exception:
        return None

def calibrate_axes(image_bgr: np.ndarray, debug: bool = False) -> Tuple[Optional[AxisCalibration], Optional[np.ndarray]]:
    """
    Detect axes, ticks, OCR labels, and use RANSAC to fit map.
    Returns (Calibration or None, debug_image).
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    debug_img = image_bgr.copy() if debug else None
    
    # 1. Detect main axis lines 
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=w*0.2, maxLineGap=50)
    
    if lines is None:
        return None, debug_img
        
    # Heuristics to find the main bottom X axis and left Y axis
    x_axis_y = -1
    y_axis_x = -1
    
    horizontal_lines = []
    vertical_lines = []
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if abs(y1 - y2) < 20:
            horizontal_lines.append((y1, min(x1, x2), max(x1, x2)))
            if debug: cv2.line(debug_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        elif abs(x1 - x2) < 20:
            vertical_lines.append((x1, min(y1, y2), max(y1, y2)))
            if debug: cv2.line(debug_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
    # X axis is usually the lowest long horizontal line (max Y) - but avoiding the very bottom edge
    if horizontal_lines:
        # Filter lines that are at the extreme bottom edge (e.g., > h - 10)
        valid_h = [l for l in horizontal_lines if l[0] < h - 10 and l[0] > h * 0.5]
        if valid_h:
            valid_h.sort(key=lambda item: item[0], reverse=True)
            x_axis_y = valid_h[0][0]
            if debug: cv2.line(debug_img, (0, x_axis_y), (w, x_axis_y), (0, 255, 255), 5)
        
    # Y axis is usually the leftmost long vertical line (min X)
    if vertical_lines:
        valid_v = [l for l in vertical_lines if l[0] > 10 and l[0] < w * 0.5]
        if valid_v:
            valid_v.sort(key=lambda item: item[0])
            y_axis_x = valid_v[0][0]
            if debug: cv2.line(debug_img, (y_axis_x, 0), (y_axis_x, h), (255, 255, 0), 5)
        
    if x_axis_y == -1 or y_axis_x == -1:
        return None, debug_img

    plot_bbox_px = (int(y_axis_x), 0, w, int(x_axis_y))

    # 2. Extract X Ticks and Labels
    # Search along the x-axis for short vertical lines
    x_ticks_points = [] # list of (x_pixel, value)
    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789.-'
    
    # Grab a slice just below the x-axis (to find tick lines sticking down or labels)
    roi_top = x_axis_y - 20
    roi_bottom = min(h, x_axis_y + 150) # look up to 150 pixels below axis
    roi_x_ticks = gray[roi_top:roi_bottom, y_axis_x:]
    
    _, roi_x_thresh = cv2.threshold(roi_x_ticks, 200, 255, cv2.THRESH_BINARY_INV)
    col_sums = np.sum(roi_x_thresh, axis=0)
    tick_indices = np.where(col_sums > 255 * 10)[0] # at least 10 pixels of ink vertically
    
    # Cluster close tick indices
    if len(tick_indices) > 0:
        clusters = []
        current_cluster = [tick_indices[0]]
        for idx in tick_indices[1:]:
            if idx - current_cluster[-1] < 30: # 30 pixels cluster distance
                current_cluster.append(idx)
            else:
                clusters.append(int(np.mean(current_cluster)))
                current_cluster = [idx]
        clusters.append(int(np.mean(current_cluster)))
        
        for cx in clusters:
            abs_x = y_axis_x + cx
            # OCR region below the tick
            box_w = 90
            box_h = 90
            ocr_box = image_bgr[min(h, x_axis_y+10):min(h, x_axis_y+10+box_h), max(0, abs_x-box_w):min(w, abs_x+box_w)]
            if debug:
                cv2.rectangle(debug_img, (max(0, abs_x-box_w), min(h, x_axis_y+10)), (min(w, abs_x+box_w), min(h, x_axis_y+10+box_h)), (0, 255, 0), 2)
                cv2.circle(debug_img, (abs_x, x_axis_y), 10, (255, 0, 255), -1)
                
            if ocr_box.shape[0] > 10 and ocr_box.shape[1] > 10:
                processed = _preprocess_for_ocr(ocr_box)
                try:
                    text = pytesseract.image_to_string(processed, config=custom_config)
                    val = _clean_ocr_text(text)
                    if val is not None:
                        x_ticks_points.append((abs_x, val))
                        if debug:
                            cv2.putText(debug_img, f"{val}", (abs_x, x_axis_y+10+box_h+40), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 200, 0), 4)
                except Exception:
                    pass

    # 3. Use RANSAC to fit X axis
    x_min, x_max = 0.0, 1.0
    x_inliers = 0
    if len(x_ticks_points) >= 2:
        X = np.array([p[0] for p in x_ticks_points]).reshape(-1, 1)
        y = np.array([p[1] for p in x_ticks_points])
        if len(np.unique(y)) > 1: # need at least 2 distinct points
            try:
                ransac = RANSACRegressor(random_state=42)
                ransac.fit(X, y)
                inlier_mask = ransac.inlier_mask_
                x_inliers = np.sum(inlier_mask)
                if x_inliers >= 2:
                    # Predict x_min at y_axis_x, x_max at w
                    x_min = float(ransac.predict([[y_axis_x]])[0])
                    x_max = float(ransac.predict([[w]])[0])
            except Exception:
                pass

    calib = AxisCalibration(
        x_min=x_min,
        x_max=x_max,
        y_min=0.0,
        y_max=1.0,
        x_inliers=int(x_inliers),
        y_inliers=0,
        plot_bbox_px=plot_bbox_px
    )
    return calib, debug_img
