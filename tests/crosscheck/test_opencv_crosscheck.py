"""CROSS-CHECK ONLY - compares our NumPy implementations with OpenCV's.

The assignment allows library functions "to cross-check your own result". This folder is the only
place where cv2.findHomography / cv2.warpPerspective / cv2.cornerHarris are called; the pipeline
(src/, main.py, tools/) never uses them, which tools/check_forbidden_api.py verifies. Nothing here
feeds any experiment result.
"""
import unittest

import cv2
import numpy as np

from tests.helpers import texture_gray, random_homography
from src import homography, warping, detection


class TestCrossCheck(unittest.TestCase):
    def test_dlt_vs_findHomography(self):
        rng = np.random.default_rng(5)
        H = random_homography(rng)
        src = rng.uniform(0, 640, (30, 2))
        dst = homography.project(H, src) + rng.normal(0, 0.3, (30, 2))
        ours = homography.dlt(src, dst, normalize=True)
        ref, _ = cv2.findHomography(src, dst, 0)            # plain least squares, all points
        c = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], float)
        d = np.linalg.norm(homography.project(ours, c) - homography.project(ref, c), axis=1)
        self.assertLess(d.max(), 0.5)

    def test_inverse_warp_vs_warpPerspective(self):
        img = texture_gray(160, 120, 3)
        rng = np.random.default_rng(6)
        H = random_homography(rng, 160, 120, 0.03)
        H = np.array([[1, 0, 30], [0, 1, 20], [0, 0, 1.0]]) @ H
        w = warping.inverse_warp(img, H, 240, 180, "bilinear")
        ours = np.zeros((180, 240), np.float32)
        m = np.zeros((180, 240), bool)
        full = np.zeros((180, 240, 1), np.float32)
        warping.paste(full, m, w)
        ours = full[..., 0]
        ref = cv2.warpPerspective(img, H, (240, 180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        core = warping.footprint_mask(H, 160, 120, (0, 0, 239, 179))
        from src.imgproc import min_filter_bool
        core = min_filter_bool(core, 5)
        # OpenCV uses fixed-point interpolation weights (1/32 steps), so allow a small difference
        self.assertLess(np.abs(ours[core] - ref[core]).max(), 0.02)

    def test_harris_response_vs_cornerHarris_ranking(self):
        img = texture_gray(200, 150, 4)
        ours = detection.harris_response(img, 2.0, 0.04)
        ref = cv2.cornerHarris(img, 5, 3, 0.04)              # Sobel + box window (ours: Sobel + Gaussian window)
        a, b = ours.ravel(), ref.ravel()
        top = np.argsort(-a)[:500]
        corr = np.corrcoef(a[top], b[top])[0, 1]
        self.assertGreater(corr, 0.3)                         # similar ranking, not identical values


if __name__ == "__main__":
    unittest.main()
