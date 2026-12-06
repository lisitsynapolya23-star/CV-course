"""Быстрые тесты без скачивания датасетов и без GPU."""
import unittest

import numpy as np

from solutions.basic_cv import (
    as_gray, edge_maps, hsv_segment, match_keypoints,
    median_denoise, threshold_comparison,
)


class BasicCVTests(unittest.TestCase):
    def test_hsv_segmentation_keeps_green(self):
        rgb = np.zeros((20, 40, 3), dtype=np.uint8)
        rgb[:, :20] = [0, 255, 0]
        rgb[:, 20:] = [255, 0, 0]
        mask, segment = hsv_segment(rgb)
        self.assertTrue(np.all(mask[:, :20] == 255))
        self.assertTrue(np.all(mask[:, 20:] == 0))
        self.assertTrue(np.all(segment[:, 20:] == 0))

    def test_median_removes_single_impulse(self):
        image = np.full((11, 11), 127, dtype=np.uint8)
        image[5, 5] = 255
        filtered = median_denoise(image, 3)
        self.assertEqual(int(filtered[5, 5]), 127)
        self.assertEqual(int(image[5, 5]), 255)  # исходник не изменён

    def test_edges_react_to_a_boundary(self):
        gray = np.zeros((100, 100), dtype=np.uint8)
        gray[:, 50:] = 255
        result = edge_maps(gray)
        self.assertEqual(set(result), {"sobel", "laplacian", "canny"})
        self.assertTrue(all(x.shape == gray.shape for x in result.values()))
        self.assertGreater(np.count_nonzero(result["canny"]), 0)
        self.assertTrue(set(np.unique(result["canny"])) <= {0, 255})

    def test_thresholds_output_binary_images(self):
        gray = np.zeros((60, 60), dtype=np.uint8)
        gray[:, 30:] = 200
        result = threshold_comparison(gray)
        for name in ("fixed", "otsu", "adaptive"):
            self.assertEqual(result[name].shape, gray.shape)
            self.assertTrue(set(np.unique(result[name])) <= {0, 255})

    def test_blank_images_match_gracefully(self):
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        result = match_keypoints(rgb, rgb)
        self.assertEqual(result["good_matches"], 0)
        self.assertIsNone(result["homography"])
        self.assertEqual(result["preview"].shape, (64, 128, 3))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            median_denoise(np.zeros((10, 10), np.uint8), 4)
        with self.assertRaises(ValueError):
            hsv_segment(np.zeros((3, 3, 3), np.uint8), (100, 0, 0), (50, 255, 255))
        with self.assertRaises(ValueError):
            as_gray(np.zeros((5, 5), np.uint8))
        with self.assertRaises(ValueError):
            edge_maps(np.zeros((10, 10), np.uint8), 100, 50)
        with self.assertRaises(ValueError):
            match_keypoints(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8), method="bad")


if __name__ == "__main__":
    unittest.main()
