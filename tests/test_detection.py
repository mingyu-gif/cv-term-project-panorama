import unittest

import numpy as np

from tests.helpers import texture_gray, texture_u8
from src import detection, imgproc


def gaussian_blob(size, cx, cy, sigma, amp=0.8):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    return (0.1 + amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))).astype(np.float32)


class TestHarris(unittest.TestCase):
    def test_square_corners(self):
        img = np.zeros((100, 100), np.float32)
        img[30:70, 30:70] = 1.0
        kps, ss = detection.harris_detect(img, {"rel_threshold": 0.1, "nms_radius": 5})
        self.assertGreaterEqual(len(kps), 4)
        for cx, cy in ((30, 30), (69, 30), (30, 69), (69, 69)):
            d = np.hypot(kps.x - cx, kps.y - cy).min()
            self.assertLess(d, 2.5, f"no corner near {(cx, cy)}")
        # every detection is near one of the 4 corners (no edge responses)
        corners = np.array([[30, 30], [69, 30], [30, 69], [69, 69]])
        d = np.linalg.norm(kps.xy[:, None] - corners[None], axis=2).min(axis=1)
        self.assertTrue(np.all(d < 4))
        self.assertTrue(np.all(kps.sigma == 1.6))   # fixed scale

    def test_nonempty_on_texture_and_flat_image(self):
        kps, _ = detection.harris_detect(texture_gray())
        self.assertGreater(len(kps), 50)
        kps, _ = detection.harris_detect(np.full((50, 50), 0.5, np.float32))
        self.assertEqual(len(kps), 0)


class TestSIFT(unittest.TestCase):
    def test_scale_space_has_two_octaves_and_right_sigmas(self):
        ss = detection.build_scale_space(texture_gray(), n_octaves=1)
        self.assertGreaterEqual(len(ss.octaves), 2)               # forced to >= 2
        ss = detection.build_scale_space(texture_gray())             # default: lecture k = sqrt(2)
        self.assertEqual(ss.gaussians[0].shape[0], 5)              # lecture slide 77: 5 Gaussian images
        self.assertEqual(ss.dogs[0].shape[0], 4)                   # and 4 DoG images per octave
        self.assertAlmostEqual(float(ss.level_sigma(1) / ss.level_sigma(0)), np.sqrt(2), places=6)
        self.assertEqual(ss.gaussians[1].shape[1:], ss.gaussians[0][2][::2, ::2].shape)
        self.assertAlmostEqual(float(ss.level_sigma(2)), 3.2, places=6)  # 2 * sigma0 starts the next octave

    def test_blob_location_and_scale(self):
        for sigma in (3.0, 6.0):
            img = gaussian_blob(128, 60.0, 70.0, sigma)
            kps, _ = detection.sift_detect(img, {"contrast_threshold": 0.01})
            self.assertGreater(len(kps), 0)
            k = int(np.argmax(np.abs(kps.response)))
            self.assertLess(np.hypot(kps.x[k] - 60, kps.y[k] - 70), 0.6 * sigma + 1)
            # DoG of a Gaussian blob peaks at a scale close to sigma (characteristic scale)
            self.assertLess(abs(np.log2(kps.sigma[k] / sigma)), 0.75)

    def test_extrema_match_brute_force(self):
        rng = np.random.default_rng(3)
        D = rng.normal(0, 1, (5, 20, 24)).astype(np.float32)
        lv, yy, xx = detection.find_dog_extrema(D, 0.5, 1)
        got = set(zip(lv.tolist(), yy.tolist(), xx.tolist()))
        ref = set()
        for l in range(1, 4):
            for y in range(1, 19):
                for x in range(1, 23):
                    v = D[l, y, x]
                    nb = np.delete(D[l - 1:l + 2, y - 1:y + 2, x - 1:x + 2].ravel(), 13)
                    if (v > 0.5 and np.all(v > nb)) or (v < -0.5 and np.all(v < nb)):
                        ref.add((l, y, x))
        self.assertEqual(got, ref)

    def test_contrast_threshold_respected(self):
        img = texture_gray()
        for thr in (0.01, 0.03):
            kps, _ = detection.sift_detect(img, {"contrast_threshold": thr})
            self.assertTrue(np.all(np.abs(kps.response) > thr))
        k1, _ = detection.sift_detect(img, {"contrast_threshold": 0.01})
        k2, _ = detection.sift_detect(img, {"contrast_threshold": 0.03})
        self.assertGreater(len(k1), len(k2))

    def test_coordinates_consistent_across_octaves(self):
        img = gaussian_blob(160, 81.0, 64.0, 9.0)
        kps, _ = detection.sift_detect(img, {"contrast_threshold": 0.01})
        k = int(np.argmax(np.abs(kps.response)))
        self.assertGreater(kps.octave[k], 0)                       # found at a coarse octave
        self.assertAlmostEqual(kps.x[k], kps.xo[k] * 2 ** kps.octave[k])
        self.assertLess(np.hypot(kps.x[k] - 81, kps.y[k] - 64), 2 ** kps.octave[k] + 0.5)

    def test_improvements_run(self):
        img = texture_gray()
        base, _ = detection.sift_detect(img)
        for imp in (["upsample"], ["subpixel"], ["edge"], ["upsample", "subpixel", "edge"]):
            kps, _ = detection.sift_detect(img, {"improvements": imp})
            self.assertGreater(len(kps), 0, imp)
            self.assertTrue(np.all(np.isfinite(kps.xy)))
        e, _ = detection.sift_detect(img, {"improvements": ["edge"]})
        self.assertLess(len(e), len(base))                         # edge test removes key-points
        u, _ = detection.sift_detect(img, {"improvements": ["upsample"]})
        self.assertIn(-1, set(u.octave.tolist()))

    def test_subpixel_improves_localisation(self):
        img = gaussian_blob(128, 60.3, 70.6, 4.0)
        kb, _ = detection.sift_detect(img, {"contrast_threshold": 0.01})
        ks, _ = detection.sift_detect(img, {"contrast_threshold": 0.01, "improvements": ["subpixel"]})
        eb = np.hypot(kb.x - 60.3, kb.y - 70.6).min()
        es = np.hypot(ks.x - 60.3, ks.y - 70.6).min()
        self.assertLessEqual(es, eb + 1e-6)


if __name__ == "__main__":
    unittest.main()
