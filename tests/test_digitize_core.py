import unittest

import numpy as np

from digitize_pxrd import pixel_to_data_coordinates


class TestDigitizeCoordinateMapping(unittest.TestCase):
    def test_linear_mapping_corners(self) -> None:
        plot_bbox = (10, 20, 110, 220)
        x = np.array([10, 60, 110], dtype=np.float32)
        y = np.array([20, 120, 220], dtype=np.float32)

        tt, intensity = pixel_to_data_coordinates(
            x_px=x,
            y_px=y,
            plot_bbox_px=plot_bbox,
            x_range=(5.0, 45.0),
            y_range=(0.0, 100.0),
            y_scale="linear",
        )

        self.assertAlmostEqual(float(tt[0]), 5.0, places=5)
        self.assertAlmostEqual(float(tt[1]), 25.0, places=5)
        self.assertAlmostEqual(float(tt[2]), 45.0, places=5)

        self.assertAlmostEqual(float(intensity[0]), 100.0, places=5)
        self.assertAlmostEqual(float(intensity[1]), 50.0, places=5)
        self.assertAlmostEqual(float(intensity[2]), 0.0, places=5)

    def test_log_mapping(self) -> None:
        plot_bbox = (0, 0, 100, 100)
        x = np.array([0, 50, 100], dtype=np.float32)
        y = np.array([0, 50, 100], dtype=np.float32)

        _tt, intensity = pixel_to_data_coordinates(
            x_px=x,
            y_px=y,
            plot_bbox_px=plot_bbox,
            x_range=(10.0, 50.0),
            y_range=(1.0, 1000.0),
            y_scale="log",
        )

        self.assertAlmostEqual(float(intensity[0]), 1000.0, delta=1e-4)
        self.assertAlmostEqual(float(intensity[2]), 1.0, delta=1e-4)
        self.assertGreater(float(intensity[1]), 20.0)
        self.assertLess(float(intensity[1]), 60.0)


if __name__ == "__main__":
    unittest.main()
