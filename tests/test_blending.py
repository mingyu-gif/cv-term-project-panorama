import unittest

import numpy as np

from tests.helpers import ROOT  # noqa: F401
from src import blending
from src.warping import Warped


def strip_pair(w=300, h=40, ov=(100, 200)):
    """Frame 1 covers x < ov[1], frame 2 covers x >= ov[0]; overlap 100 px wide."""
    m1 = np.zeros((h, w), bool)
    m2 = np.zeros((h, w), bool)
    m1[:, :ov[1]] = True
    m2[:, ov[0]:] = True
    a = Warped(np.full((h, w, 3), 0.2, np.float32) * m1[..., None], m1, 0, 0)
    b = Warped(np.full((h, w, 3), 0.8, np.float32) * m2[..., None], m2, 0, 0)
    return a, b, (50.0, h / 2), (250.0, h / 2)


class TestBlending(unittest.TestCase):
    def test_hard_seam(self):
        a, b, c1, c2 = strip_pair()
        r = blending.blend_pair(a, b, c1, c2, 0)
        al = r["alpha"][r["overlap"]]
        self.assertTrue(set(np.unique(al)).issubset({0.0, 1.0}))
        row = r["blended"][20, :, 0]
        self.assertTrue(np.all(row[:150] == np.float32(0.2)))      # middle of [100, 199] is 149.5
        self.assertTrue(np.all(row[150:] == np.float32(0.8)))

    def test_band_widths(self):
        a, b, c1, c2 = strip_pair()
        for band in (10, 50, 200):
            r = blending.blend_pair(a, b, c1, c2, band)
            al = r["alpha"][20]
            ov = r["overlap"][20]
            x = np.arange(300)
            mid = 149.5
            expect = np.clip(0.5 - (x - mid) / band, 0, 1)
            np.testing.assert_allclose(al[ov], expect[ov], atol=1e-6)
            self.assertTrue(np.all(np.diff(al[ov]) <= 1e-9))       # monotone 1 -> 0
            if band == 10:
                self.assertEqual(al[100], 1.0)
                self.assertEqual(al[199], 0.0)
            if band == 200:                                         # band wider than the overlap: clipped
                self.assertLess(al[100], 1.0)
                self.assertGreater(al[199], 0.0)

    def test_whole_overlap(self):
        a, b, c1, c2 = strip_pair()
        r = blending.blend_pair(a, b, c1, c2, "whole")
        al = r["alpha"][20, 100:200]
        self.assertAlmostEqual(float(al[0]), 1.0)
        self.assertAlmostEqual(float(al[-1]), 0.0)
        np.testing.assert_allclose(np.diff(al), -1 / 99, atol=1e-6)
        out = r["blended"][20, :, 0]
        np.testing.assert_allclose(out[100:200], 0.2 * al + 0.8 * (1 - al), atol=1e-6)

    def test_constant_images_blend_to_constant(self):
        a, b, c1, c2 = strip_pair()
        b = Warped(np.where(b.mask[..., None], 0.2, 0).astype(np.float32), b.mask, 0, 0)
        for band in (0, 10, 50, 200, "whole"):
            r = blending.blend_pair(a, b, c1, c2, band)
            np.testing.assert_allclose(r["blended"][r["mask"]], 0.2, atol=1e-6)
            m = blending.blend_metrics(r)
            self.assertAlmostEqual(m["ghost_mean"], 0.0, places=6)
            self.assertAlmostEqual(m["misalign_mean"], 0.0, places=6)

    def test_metrics_tradeoff(self):
        """Exposure step: hard seam -> visible seam, no ghost; whole -> invisible seam, ghost > 0."""
        a, b, c1, c2 = strip_pair()
        hard = blending.blend_metrics(blending.blend_pair(a, b, c1, c2, 0))
        whole = blending.blend_metrics(blending.blend_pair(a, b, c1, c2, "whole"))
        self.assertGreater(hard["seam_excess_grad"], whole["seam_excess_grad"])
        self.assertEqual(hard["ghost_mean"], 0.0)
        self.assertGreater(whole["ghost_mean"], 0.0)

    def test_direction_reversed(self):
        a, b, c1, c2 = strip_pair()
        r = blending.blend_pair(b, a, c2, c1, "whole")             # frame 1 on the right now
        al = r["alpha"][20, 100:200]
        self.assertAlmostEqual(float(al[0]), 0.0)
        self.assertAlmostEqual(float(al[-1]), 1.0)

    def test_sequential_three_frames(self):
        h, w = 30, 400
        frames, cents = [], []
        for k, (x0, x1) in enumerate(((0, 200), (100, 300), (200, 400))):
            m = np.zeros((h, w), bool)
            m[:, x0:x1] = True
            frames.append(Warped(np.full((h, w, 3), 0.5, np.float32), m, 0, 0))
            cents.append(((x0 + x1 - 1) / 2, h / 2))
        for band in (0, 50, "whole"):
            pano, mask = blending.composite(frames, cents, w, h, band)
            self.assertTrue(mask.all())
            np.testing.assert_allclose(pano, 0.5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
