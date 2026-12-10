import unittest

import numpy as np

from tests.helpers import random_homography
from src import homography as hg


class TestDLT(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.H = random_homography(self.rng)

    def test_exact_recovery(self):
        c = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], float)
        for n in (4, 20):
            src = self.rng.uniform(0, 640, (n, 2))
            dst = hg.project(self.H, src)
            Hn = hg.dlt(src, dst, True)
            np.testing.assert_allclose(Hn, self.H, rtol=1e-9, atol=1e-11)
            # without normalisation A^T A has entries ~ (pixel coordinates)^4: its condition number is
            # squared, so even exact data loses ~6 digits (still far below a pixel)
            Hu = hg.dlt(src, dst, False)
            self.assertLess(np.abs(hg.project(Hu, c) - hg.project(self.H, c)).max(), 1e-2)
            self.assertGreater(np.abs(Hu - self.H).max(), np.abs(Hn - self.H).max())

    def test_normalization_transform(self):
        pts = self.rng.uniform(100, 900, (30, 2))
        T = hg.normalization_transform(pts)
        q = (hg.to_h(pts) @ T.T)[:, :2]
        np.testing.assert_allclose(q.mean(axis=0), 0, atol=1e-10)
        self.assertAlmostEqual(float(np.linalg.norm(q, axis=1).mean()), np.sqrt(2), places=10)
        # de-normalisation: the same H with or without normalisation for noisy points
        src = self.rng.uniform(0, 640, (40, 2))
        dst = hg.project(self.H, src) + self.rng.normal(0, 0.5, (40, 2))
        Hn, info_n = hg.dlt(src, dst, True, return_info=True)
        Hu, info_u = hg.dlt(src, dst, False, return_info=True)
        e_n = hg.reprojection_errors(Hn, src, dst).mean()
        e_u = hg.reprojection_errors(Hu, src, dst).mean()
        self.assertLess(e_n, 1.0)
        self.assertLess(e_u, 2.0)
        self.assertLess(info_n["cond_AtA"], info_u["cond_AtA"])    # normalisation improves conditioning

    def test_batch_equals_single(self):
        src = self.rng.uniform(0, 640, (5, 4, 2))
        dst = np.stack([hg.project(self.H, s) for s in src])
        Hb = hg.dlt_batch(src, dst, True)
        for k in range(5):
            np.testing.assert_allclose(Hb[k], self.H, rtol=1e-5, atol=1e-8)
        Hb = hg.dlt_batch(src, dst, False)
        c = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], float)
        self.assertLess(np.abs(hg.project(Hb[0], c) - hg.project(self.H, c)).max(), 1e-2)

    def test_degenerate(self):
        good = np.array([[[0, 0], [100, 0], [100, 100], [0, 100]]], float)
        col = np.array([[[0, 0], [50, 50], [100, 100], [0, 100]]], float)
        dup = np.array([[[0, 0], [0, 0], [100, 100], [0, 100]]], float)
        self.assertFalse(hg.degenerate_samples(good)[0])
        self.assertTrue(hg.degenerate_samples(col)[0])
        self.assertTrue(hg.degenerate_samples(dup)[0])
        self.assertIsNone(hg.dlt(good[0][:3], good[0][:3]))         # < 4 points

    def test_required_iterations(self):
        self.assertEqual(hg.required_iterations(1.0), 1)
        self.assertEqual(hg.required_iterations(0.0), float("inf"))
        self.assertEqual(hg.required_iterations(0.5, 0.99), int(np.ceil(np.log(0.01) / np.log(1 - 0.5 ** 4))))
        self.assertEqual(hg.required_iterations(0.5, 0.99), 72)
        self.assertGreater(hg.required_iterations(0.2), hg.required_iterations(0.6))


class TestRANSAC(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.H = random_homography(rng)
        n_in, n_out = 140, 60
        src = rng.uniform(0, 640, (n_in + n_out, 2))
        dst = hg.project(self.H, src) + rng.normal(0, 0.7, (n_in + n_out, 2))
        dst[n_in:] = rng.uniform(0, 640, (n_out, 2))               # 30 % outliers
        self.src, self.dst, self.n_in = src, dst, n_in

    def test_recovers_inliers(self):
        r = hg.ransac_homography(self.src, self.dst, 500, 3.0, refit=True, seed=0)
        truth = np.zeros(len(self.src), bool)
        truth[:self.n_in] = True
        self.assertEqual(r["status"], "ok")
        self.assertGreaterEqual((r["inliers"] & truth).sum(), 0.95 * self.n_in)
        self.assertLessEqual((r["inliers"] & ~truth).sum(), 3)
        c = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], float)
        self.assertLess(np.linalg.norm(hg.project(r["H"], c) - hg.project(self.H, c), axis=1).max(), 3.0)

    def test_refit_beats_sample_model(self):
        errs_s, errs_r = [], []
        clean = self.src[:self.n_in]
        truth = hg.project(self.H, clean)
        for seed in range(5):
            r = hg.ransac_homography(self.src, self.dst, 200, 3.0, refit=True, seed=seed)
            errs_s.append(np.linalg.norm(hg.project(r["H_sample"], clean) - truth, axis=1).mean())
            errs_r.append(np.linalg.norm(hg.project(r["H"], clean) - truth, axis=1).mean())
        self.assertLess(np.mean(errs_r), np.mean(errs_s))

    def test_seed_reproducible(self):
        a = hg.ransac_homography(self.src, self.dst, 100, 3.0, seed=7)
        b = hg.ransac_homography(self.src, self.dst, 100, 3.0, seed=7)
        np.testing.assert_array_equal(a["H"], b["H"])
        self.assertEqual(a["best_sample"], b["best_sample"])

    def test_insufficient_and_degenerate(self):
        r = hg.ransac_homography(self.src[:3], self.dst[:3])
        self.assertEqual(r["status"], "insufficient_matches")
        line = np.c_[np.arange(10.0), 2 * np.arange(10.0)]
        r = hg.ransac_homography(line, line + 1, 50, 3.0)
        self.assertEqual(r["status"], "no_valid_model")
        self.assertEqual(r["n_degenerate"], 50)

    def test_degenerate_check_can_be_disabled(self):
        a = hg.ransac_homography(self.src, self.dst, 200, 3.0, seed=1)
        b = hg.ransac_homography(self.src, self.dst, 200, 3.0, seed=1, check_degenerate=False)
        self.assertTrue(a["degenerate_check"])
        self.assertFalse(b["degenerate_check"])
        self.assertEqual(a["n_degenerate"], b["n_degenerate"])      # counted either way
        self.assertEqual(b["status"], "ok")

    def test_trace_monotone(self):
        r = hg.ransac_homography(self.src, self.dst, 100, 3.0, seed=0, keep_trace=True)
        self.assertTrue(np.all(np.diff(r["trace"]) >= 0))
        self.assertEqual(r["trace"][-1], r["n_inliers_sample"])


if __name__ == "__main__":
    unittest.main()
