import unittest

import cv2
import pandas as pd
import numpy as np

from digitize_pxrd import (
    AxisMetadata,
    _safe_curve_label,
    _select_replot_intensity_column,
    curves_to_dataframe,
    extract_curves_from_plot,
)
from pxrd_types import PipelineSettings


class TestDigitizeCurves(unittest.TestCase):
    def _make_synthetic_plot(self) -> np.ndarray:
        h, w = 220, 420
        img = np.full((h, w, 3), 255, dtype=np.uint8)

        # Draw plot frame.
        cv2.rectangle(img, (15, 15), (w - 15, h - 15), (0, 0, 0), 2)

        # Curve 1 (red).
        pts1 = []
        for x in range(20, w - 20):
            y = int(70 + 25 * np.sin((x - 20) / 28.0))
            pts1.append((x, y))
        cv2.polylines(img, [np.array(pts1, dtype=np.int32)], False, (40, 40, 220), 2)

        # Curve 2 (blue).
        pts2 = []
        for x in range(20, w - 20):
            y = int(145 + 22 * np.cos((x - 20) / 33.0))
            pts2.append((x, y))
        cv2.polylines(img, [np.array(pts2, dtype=np.int32)], False, (220, 80, 40), 2)

        return img

    def _make_noisy_single_curve_plot(self) -> np.ndarray:
        h, w = 240, 460
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        cv2.rectangle(img, (18, 18), (w - 18, h - 18), (0, 0, 0), 2)

        pts = []
        for x in range(24, w - 24):
            y = int(140 - 35 * np.exp(-((x - 180.0) ** 2) / (2 * 42.0 * 42.0)) + 0.04 * (x - 24))
            pts.append((x, y))
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (20, 20, 20), 2)

        rng = np.random.default_rng(123)
        for _ in range(500):
            x = int(rng.integers(20, w - 20))
            y = int(rng.integers(20, h - 20))
            if rng.random() < 0.12:
                cv2.circle(img, (x, y), 1, (0, 0, 0), -1)
        return img

    def test_multi_curve_extraction_on_synthetic(self) -> None:
        plot = self._make_synthetic_plot()
        curves = extract_curves_from_plot(plot, curve_hint_count=2)
        self.assertGreaterEqual(len(curves), 2)

    def test_single_curve_not_split_by_noise(self) -> None:
        plot = self._make_noisy_single_curve_plot()
        curves = extract_curves_from_plot(plot, curve_hint_count=1)
        self.assertEqual(len(curves), 1)

    def test_dataframe_schema(self) -> None:
        x = np.linspace(0, 200, 201, dtype=np.float32)
        c1 = (1, x, 50 + 10 * np.sin(x / 20.0))
        c2 = (2, x, 120 + 12 * np.cos(x / 26.0))

        axis = AxisMetadata(
            plot_bbox_norm=(0.0, 0.0, 1.0, 1.0),
            x_min=5.0,
            x_max=45.0,
            y_min=0.0,
            y_max=100.0,
            y_scale="linear",
            curve_names=[{"curve_index": 1, "label": "curve 1"}, {"curve_index": 2, "label": "curve 2"}],
        )
        settings = PipelineSettings()

        df = curves_to_dataframe(
            curves_px=[c1, c2],
            axis=axis,
            plot_bbox_px=(0, 0, 200, 200),
            settings=settings,
        )

        expected_cols = {
            "curve_id",
            "curve_label",
            "two_theta",
            "intensity_raw",
            "intensity_smooth",
            "intensity_baseline_corrected",
            "x_pixel",
            "y_pixel",
        }
        self.assertEqual(set(df.columns), expected_cols)
        self.assertFalse(df.empty)
        self.assertGreaterEqual(df["curve_id"].nunique(), 2)

    def test_smoothing_reduces_high_frequency_noise(self) -> None:
        x = np.linspace(0, 320, 321, dtype=np.float32)
        trend = 210.0 - 95.0 * np.exp(-((x - 140.0) ** 2) / (2.0 * 34.0 * 34.0))
        rng = np.random.default_rng(77)
        noise = rng.normal(0.0, 2.8, size=x.size)
        spikes = np.zeros_like(x, dtype=np.float64)
        spike_idx = rng.choice(x.size, size=14, replace=False)
        spikes[spike_idx] = rng.normal(0.0, 12.0, size=spike_idx.size)
        y_noisy = np.clip(trend + noise + spikes, 8.0, 312.0)
        c1 = (1, x, y_noisy.astype(np.float32))

        axis = AxisMetadata(
            plot_bbox_norm=(0.0, 0.0, 1.0, 1.0),
            x_min=5.0,
            x_max=45.0,
            y_min=0.0,
            y_max=1800.0,
            y_scale="linear",
            curve_names=[{"curve_index": 1, "label": "curve 1"}],
        )
        settings = PipelineSettings(savgol_window=21, savgol_polyorder=3, baseline_correction=False)

        df = curves_to_dataframe(
            curves_px=[c1],
            axis=axis,
            plot_bbox_px=(0, 0, 320, 320),
            settings=settings,
        )
        part = df[df["curve_id"] == 1].sort_values("two_theta")
        raw = part["intensity_raw"].to_numpy(dtype=float)
        smooth = part["intensity_smooth"].to_numpy(dtype=float)

        raw_roughness = float(np.median(np.abs(np.diff(raw))))
        smooth_roughness = float(np.median(np.abs(np.diff(smooth))))
        self.assertLess(smooth_roughness, 0.75 * raw_roughness)

    def test_replot_prefers_smooth_over_baseline(self) -> None:
        df = pd.DataFrame(
            {
                "two_theta": [1.0, 2.0, 3.0],
                "intensity_raw": [500.0, 600.0, 550.0],
                "intensity_smooth": [510.0, 590.0, 560.0],
                "intensity_baseline_corrected": [10.0, 25.0, 12.0],
            }
        )
        self.assertEqual(_select_replot_intensity_column(df), "intensity_smooth")

    def test_curve_label_nan_fallback(self) -> None:
        self.assertEqual(_safe_curve_label(float("nan"), "curve_1"), "curve_1")
        self.assertEqual(_safe_curve_label("nan", "curve_1"), "curve_1")
        self.assertEqual(_safe_curve_label("Valid Label", "curve_1"), "Valid Label")


if __name__ == "__main__":
    unittest.main()
