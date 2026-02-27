import cv2
import sys
from ocr_axis import calibrate_axes

def main():
    img_path = "graph_crops/10.1002_adfm.201505380_graph_pages/page_001_graph_01.png"
    print(f"Loading {img_path}...")
    img = cv2.imread(img_path)
    if img is None:
        print("Failed to load image")
        sys.exit(1)
        
    print(f"Shape: {img.shape}")
    res, debug_img = calibrate_axes(img, debug=True)
    if debug_img is not None:
        cv2.imwrite("debug_ocr.png", debug_img)
        print("Saved debug_ocr.png")
    if res:
        print("Calibration Success!")
        print(f"  bbox: {res.plot_bbox_px}")
        print(f"  x_min: {res.x_min:.2f}")
        print(f"  x_max: {res.x_max:.2f}")
        print(f"  inliers: {res.x_inliers}")
    else:
        print("Calibration Failed.")

if __name__ == "__main__":
    main()
