import cv2
import numpy as np
import time
from digitize_pxrd import _dp_shortest_path, _extract_curve_masks_from_plot, _track_curve_points

img = cv2.imread("graph_crops/10.1002_adfm.201505380_graph_pages/page_001_graph_01.png")
if img is not None:
    print(f"Image shape: {img.shape}")
    t0 = time.time()
    masks = _extract_curve_masks_from_plot(img)
    t1 = time.time()
    print(f"Extracted {len(masks)} masks in {t1-t0:.2f}s")
    for i, m in enumerate(masks):
        t2 = time.time()
        res = _track_curve_points(m, img)
        t3 = time.time()
        print(f"Tracked mask {i} in {t3-t2:.2f}s, success: {res is not None}")
