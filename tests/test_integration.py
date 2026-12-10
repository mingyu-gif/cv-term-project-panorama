"""Integration tests on synthetic data with a known answer (not project data)."""
import unittest

import numpy as np

from tests.helpers import texture_u8
import test_pairs                                   # the provided file, unmodified
from src import synthetic, pipeline, homography, warping, blending
from src.config import load_pipeline_config


def feats(gray_u8, cfg, det="sift"):
    return pipeline.extract_features(gray_u8.astype(np.float32) / 255.0, pipeline.feature_settings(cfg, det))


class TestProvidedScorer(unittest.TestCase):
    """test_pairs.downscaled_copy / rotated_copy / correct_matches with OUR detector+descriptor+matcher."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_pipeline_config()
        cls.img = texture_u8(640, 480, seed=11)

    def score(self, copy, T, det="sift"):
        ka, da = feats(self.img, self.cfg, det)
        kb, db = feats(copy, self.cfg, det)
        from src.matching import match_descriptors
        m = match_descriptors(da, db, 0.75)
        ok = test_pairs.correct_matches(ka.xy, kb.xy, m, T)
        return ok

    def test_downscaled_and_rotated_copies(self):
        for f in test_pairs.FACTORS:
            ok = self.score(*test_pairs.downscaled_copy(self.img, f))
            # the lecture baseline is weak at 3x (1.58 octaves; window fixed per octave): just a signal
            self.assertGreater(ok.sum(), 5, f"downscaled {f}")
        for a in test_pairs.ANGLES:
            ok = self.score(*test_pairs.rotated_copy(self.img, a))
            self.assertGreater(ok.sum(), 30, f"rotated {a}")
            # the baseline orientation is the centre of a 10-degree bin, so a 15-degree rotation
            # (not a multiple of 10) is measurably harder; only require a clear signal there
            self.assertGreater(ok.mean(), 0.3 if a % 10 else 0.5, f"rotated {a}")

    def test_harris_runs_with_same_descriptor(self):
        ok = self.score(*test_pairs.rotated_copy(self.img, 90), det="harris")
        self.assertGreater(ok.sum(), 20)

    def test_empty_matches(self):
        ok = test_pairs.correct_matches(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2), int), np.eye(3))
        self.assertEqual(len(ok), 0)


class TestSyntheticPanorama(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_pipeline_config()
        cls.seq = synthetic.rotation_sequence(3, 14.0, 640, 360, 70.0, seed=2)
        cls.gray = [blending.luminance(f) for f in cls.seq["frames"]]
        s = pipeline.feature_settings(cls.cfg)
        cls.f = {i: pipeline.extract_features(g, s) for i, g in enumerate(cls.gray)}
        cls.pairs = pipeline.pairwise_homographies(cls.f, 3, cls.cfg)

    def test_pairwise_matches_ground_truth(self):
        ys, xs = np.mgrid[0:360:20, 0:640:20]
        grid = np.c_[xs.ravel(), ys.ravel()].astype(float)
        for i, r in enumerate(self.pairs):
            self.assertEqual(r["status"], "ok")
            Hgt = self.seq["H_pairwise"][i]
            q = homography.project(Hgt, grid)
            ov = (q[:, 0] >= 0) & (q[:, 0] <= 639) & (q[:, 1] >= 0) & (q[:, 1] <= 359)   # overlap only
            err = np.linalg.norm(homography.project(r["H"], grid[ov]) - q[ov], axis=1)
            self.assertLess(err.mean(), 1.0, f"pair {i}")
            self.assertLess(err.max(), 2.5, f"pair {i}")

    def test_stitch_outputs(self):
        Hp = [r["H"] for r in self.pairs]
        for ref in ("first", "middle"):
            st = pipeline.stitch(self.seq["frames"], Hp, self.cfg, reference=ref)
            pano, mask = st["panorama"], st["mask"]
            self.assertTrue(np.all(np.isfinite(pano)))
            self.assertGreaterEqual(pano.min(), 0.0)
            self.assertLessEqual(pano.max(), 1.0 + 1e-5)
            self.assertEqual(pano.shape[:2], mask.shape)
            self.assertGreater(pano.shape[1], 640 * 1.3)
            self.assertEqual(st["placed"], [0, 1, 2])
        # with ground-truth H the warped frames agree in the overlap (no misalignment)
        st = pipeline.stitch(self.seq["frames"], self.seq["H_pairwise"], self.cfg, band=0, keep_warped=True)
        w0, w1 = st["warped"][0], st["warped"][1]
        pr = blending.blend_pair(w0, w1, st["centres"][0], st["centres"][1], 0)
        m = blending.blend_metrics(pr)
        self.assertLess(m["misalign_mean"], 0.03)

    def test_parallax_breaks_single_homography(self):
        seq = synthetic.parallax_sequence(2, 0.5, 640, 360, seed=1)
        s = pipeline.feature_settings(self.cfg)
        f = {i: pipeline.extract_features(blending.luminance(im), s) for i, im in enumerate(seq["frames"])}
        r = pipeline.estimate_pair(f[0], f[1], self.cfg)
        self.assertEqual(r["status"], "ok")
        # one homography explains one depth layer only: the inliers concentrate on either the near
        # board or the background (whichever has more matches), the other layer is rejected
        near = seq["near_masks"][0]
        xy = np.round(r["src"]).astype(int)
        on_near = near[xy[:, 1], xy[:, 0]]
        self.assertGreaterEqual(on_near.sum(), 5)
        self.assertGreaterEqual((~on_near).sum(), 5)
        self.assertGreater(abs(r["inliers"][on_near].mean() - r["inliers"][~on_near].mean()), 0.5)


if __name__ == "__main__":
    unittest.main()
