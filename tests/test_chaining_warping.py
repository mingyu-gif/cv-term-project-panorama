import unittest

import numpy as np

from tests.helpers import texture_gray, random_homography
from src import chaining, warping
from src.homography import project


def T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])


class TestChaining(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.P = [random_homography(rng, strength=0.02) for _ in range(4)]   # H_{i->i+1}

    def test_direction_first_and_middle(self):
        pts = np.array([[10.0, 20.0], [300.0, 200.0]])
        for ref in (0, 2, 4):
            Hs = chaining.chain_to_reference(self.P, ref)
            np.testing.assert_allclose(Hs[ref], np.eye(3))
            for j in range(5):
                # walk the chain point by point
                p = pts.copy()
                if j < ref:
                    for k in range(j, ref):
                        p = project(self.P[k], p)
                else:
                    for k in range(j - 1, ref - 1, -1):
                        p = project(np.linalg.inv(self.P[k]), p)
                np.testing.assert_allclose(project(Hs[j], pts), p, rtol=1e-7, atol=1e-6)

    def test_chain_between_and_reference(self):
        H02 = chaining.chain_between(self.P, 0, 2)
        np.testing.assert_allclose(H02, (self.P[1] @ self.P[0]) / (self.P[1] @ self.P[0])[2, 2])
        H20 = chaining.chain_between(self.P, 2, 0)
        np.testing.assert_allclose(H20 @ H02 / (H20 @ H02)[2, 2], np.eye(3), atol=1e-9)
        self.assertEqual(chaining.resolve_reference("middle", 5), 2)
        self.assertEqual(chaining.resolve_reference("middle", 4), 1)
        self.assertEqual(chaining.resolve_reference("first", 4), 0)

    def test_broken_link(self):
        P = list(self.P)
        P[1] = None
        Hs = chaining.chain_to_reference(P, 0)
        self.assertIsNotNone(Hs[1])
        self.assertTrue(all(H is None for H in Hs[2:]))


class TestWarping(unittest.TestCase):
    def setUp(self):
        self.img = np.stack([texture_gray(80, 60, s) for s in (0, 1, 2)], axis=2)

    def test_identity_inverse(self):
        for interp in ("nearest", "bilinear"):
            w = warping.inverse_warp(self.img, np.eye(3), 80, 60, interp)
            self.assertEqual((w.x0, w.y0), (0, 0))
            np.testing.assert_allclose(w.data[:60, :80], self.img, atol=1e-5)
            self.assertTrue(w.mask[:60, :80].all())

    def test_integer_translation(self):
        for method in ("inverse", "forward"):
            for interp in ("nearest", "bilinear"):
                w = warping.warp(self.img, T(5, 3), 100, 80, method, interp)
                full = np.zeros((80, 100, 3), np.float32)
                fm = np.zeros((80, 100), bool)
                warping.paste(full, fm, w)
                np.testing.assert_allclose(full[3:63, 5:85], self.img, atol=1e-4, err_msg=f"{method}/{interp}")
                self.assertEqual(int(fm.sum()), 80 * 60)
                self.assertEqual(warping.count_holes(w)[0], 0)

    def test_rotation_against_analytic(self):
        a = np.radians(20)
        c = np.array([[1, 0, -40], [0, 1, -30], [0, 0, 1.0]])
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        H = T(60, 50) @ R @ c
        w = warping.inverse_warp(self.img, H, 120, 100, "bilinear")
        full = np.zeros((100, 120, 3), np.float32)
        fm = np.zeros((100, 120), bool)
        warping.paste(full, fm, w)
        # sample the source analytically at random canvas points well inside the footprint
        rng = np.random.default_rng(0)
        Hinv = np.linalg.inv(H)
        for _ in range(50):
            q = rng.uniform(0, [119, 99])
            s = project(Hinv, q[None])[0]
            if not (1 <= s[0] <= 78 and 1 <= s[1] <= 58):
                continue
            qi = np.round(q).astype(int)
            s = project(Hinv, qi[None].astype(float))[0]
            x0, y0 = int(np.floor(s[0])), int(np.floor(s[1]))
            fx, fy = s[0] - x0, s[1] - y0
            ref = ((1 - fx) * (1 - fy) * self.img[y0, x0] + fx * (1 - fy) * self.img[y0, x0 + 1]
                   + (1 - fx) * fy * self.img[y0 + 1, x0] + fx * fy * self.img[y0 + 1, x0 + 1])
            self.assertTrue(fm[qi[1], qi[0]])
            np.testing.assert_allclose(full[qi[1], qi[0]], ref, atol=1e-4)
        # pixel count of the footprint ~ area of the rotated rectangle
        self.assertLess(abs(fm.sum() - 79 * 59) / (79 * 59), 0.05)

    def test_forward_magnification_has_holes_inverse_none(self):
        S = np.diag([2.5, 2.5, 1.0])
        inv = warping.warp(self.img, S, 220, 170, "inverse", "nearest")
        self.assertEqual(warping.count_holes(inv)[0], 0)
        fwd_n = warping.warp(self.img, S, 220, 170, "forward", "nearest")
        fwd_b = warping.warp(self.img, S, 220, 170, "forward", "bilinear")
        hn, hb = warping.count_holes(fwd_n)[0], warping.count_holes(fwd_b)[0]
        self.assertGreater(hn, 1000)
        self.assertGreater(hb, 0)
        self.assertLess(hb, hn)                                    # splatting to 4 pixels fills more

    def test_black_content_is_not_a_hole(self):
        img = self.img.copy()
        img[10:40, 10:50] = 0.0                                    # genuinely black region
        w = warping.warp(img, T(2, 2), 90, 70, "forward", "nearest")
        self.assertEqual(warping.count_holes(w)[0], 0)
        self.assertTrue(w.mask[12:42, 12:52].all())

    def test_canvas_and_stretch(self):
        Hs = [np.eye(3), T(50, 0)]
        cv = warping.compute_canvas(Hs, [(80, 60), (80, 60)], 10000, 0)
        self.assertEqual((cv["width"], cv["height"]), (130, 60))
        self.assertFalse(cv["clipped"])
        self.assertAlmostEqual(warping.area_stretch(np.eye(3), 80, 60), 1.0)
        self.assertAlmostEqual(warping.area_stretch(np.diag([2.0, 1.5, 1.0]), 80, 60), 3.0)

    def test_behind_plane_is_unbounded_and_clipped(self):
        # a frame rotated by 100 degrees about the vertical axis relative to the reference
        f = 300.0
        K = np.array([[f, 0, 40], [0, f, 30], [0, 0, 1.0]])
        a = np.radians(100)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        H = K @ R @ np.linalg.inv(K)
        self.assertEqual(warping.area_stretch(H, 80, 60), float("inf"))
        cv = warping.compute_canvas([np.eye(3), H], [(80, 60), (80, 60)], 2000, 0)
        self.assertTrue(cv["unbounded"] and cv["clipped"])
        self.assertLessEqual(cv["width"], 2001)
        # warping does not crash and only fills pixels in front of the camera
        w = warping.inverse_warp(self.img, cv["to_canvas"][1], cv["width"], cv["height"])
        if w is not None:
            self.assertTrue(np.all(np.isfinite(w.data)))


if __name__ == "__main__":
    unittest.main()
