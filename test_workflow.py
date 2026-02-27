import cv2
import numpy as np
from pathlib import Path
import os
import sys

sys.path.append(str(Path(__file__).parent))
from digitize_pxrd import extract_curves_from_plot

def main():
    print("Testing DP extraction script...")
    
    # Create a synthetic image for testing curve extraction
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # Draw a mock PXRD curve (dark line)
    for x in range(50, 550):
        # A simple curve: baseline + a peak around x=300
        baseline = 250
        peak = 150 * np.exp(-((x - 300) ** 2) / 400)
        y = int(baseline - peak)
        cv2.circle(img, (x, y), 2, (0, 0, 0), -1)
        
    print(f"Created synthetic image with shape: {img.shape}")
    
    extracted = extract_curves_from_plot(img)
    print(f"Number of curves extracted: {len(extracted)}")
    
    if len(extracted) > 0:
        x_dense, y_dense, gap_ratio = extracted[0]
        print(f"Extracted curve gap ratio: {gap_ratio:.4f}")
        print(f"Extracted curve length: {x_dense.size} points")
        print("Success!")
    else:
        print("Failed to extract any curve.")

if __name__ == "__main__":
    main()
