import unittest

import numpy as np

from tests.helpers import texture_gray
from src import detection, description
from src.sift_variants import IMPROVEMENTS


class TestDescriptor(unittest.TestCase):
    def test_shape_and_unit_norm(self):
        kps, ss = detection.sift_detect(texture_gray())
        k2, d = description.sift_describe(kps, ss)
        self.assertEqual(d.shape, (len(k2), 128))
        self.assertGreater(len(k2), 50)
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5)
        self.assertTrue(np.all(d >= 0))
        self.assertTrue(np.all(np.isfinite(d)))
        self.assertTrue(np.all((k2.angle >= 0) & (k2.angle < 2 * np.pi)))

    def test_orientation_of_a_ramp(self):
        # intensity increasing along +x -> gradient orientation 0 rad; along +y -> pi/2
        y, x = np.mgrid[0:64, 0:64].astype(np.float32)
        for img, expected in ((x / 64.0, 0.0), (y / 64.0, np.pi / 2), (1 - x / 64.0, np.pi)):
            kps = detection.Keypoints(np.array([32.0]), np.array([32.0]), np.array([1.6]), np.array([0]),
                                      np.array([0]), np.array([0.0]), np.array([32.0]), np.array([32.0]),
                                      np.array([1.0]))
            ss = detection.ScaleSpace([img[None]], [0], 1.6, 1)
            out = description.assign_orientations(kps, ss)
            # baseline returns the centre of the 10-degree bin
            diff = np.angle(np.exp(1j * (out.angle[0] - expected)))
            self.assertLessEqual(abs(diff), np.radians(5) + 1e-9)
            out = description.assign_orientations(kps, ss, ["orient_interp"])
            diff = np.angle(np.exp(1j * (out.angle[0] - expected)))
            self.assertLessEqual(abs(diff), np.radians(5) + 1e-9)

    def test_rotation_invariance_90deg(self):
        img = texture_gray(200, 200, seed=4)
        rot = np.rot90(img).copy()          # counter-clockwise on screen
        kps = detection.Keypoints(np.array([100.0]), np.array([100.0]), np.array([1.6]), np.array([0]),
                                  np.array([0]), np.array([0.0]), np.array([100.0]), np.array([100.0]),
                                  np.array([1.0]))
        # the centre (100, 100) of a 200x200 image moves to (100, 99) under rot90
        kps_r = kps.subset([0])
        kps_r.x = np.array([100.0]); kps_r.y = np.array([99.0])
        kps_r.xo = kps_r.x.copy(); kps_r.yo = kps_r.y.copy()
        for imp in ([], ["trilinear", "gauss_weight"]):
            _, ss = detection.harris_detect(img)
            _, ssr = detection.harris_detect(rot)
            k1, d1 = description.sift_describe(kps, ss, imp)
            k2, d2 = description.sift_describe(kps_r, ssr, imp)
            # a 90-degree rotation is a multiple of the 10-degree bin -> almost identical descriptors
            self.assertGreater(float(d1[0] @ d2[0]), 0.97, imp)

    def test_border_keypoints_are_safe(self):
        img = texture_gray(120, 90)
        _, ss = detection.harris_detect(img)
        xs = np.array([0.0, 119.0, 2.0, 60.0])
        ys = np.array([0.0, 89.0, 45.0, 1.0])
        n = len(xs)
        kps = detection.Keypoints(xs, ys, np.full(n, 1.6), np.zeros(n, int), np.zeros(n, int), np.zeros(n),
                                  xs.copy(), ys.copy(), np.ones(n))
        k2, d = description.sift_describe(kps, ss)
        self.assertTrue(np.all(np.isfinite(d)))
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5)

    def test_all_improvements_keep_unit_norm(self):
        img = texture_gray()
        for name in IMPROVEMENTS:
            kps, ss = detection.sift_detect(img, {"improvements": [name]})
            k2, d = description.sift_describe(kps, ss, [name])
            self.assertEqual(d.shape[1], 128, name)
            np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-4, err_msg=name)
        kps, ss = detection.sift_detect(img)
        k1, _ = description.sift_describe(kps, ss)
        k2, _ = description.sift_describe(kps, ss, ["multi_orient"])
        self.assertGreaterEqual(len(k2), len(k1))
        raw = np.array([[10.0] + [1.0] * 127])
        d_clip = description.normalize_descriptors(raw, ["clip"])[0][0]
        d_plain = description.normalize_descriptors(raw)[0][0]
        # clipping at 0.2 then renormalising reduces the dominance of the large bin (10:1 -> 0.2:0.066)
        self.assertAlmostEqual(float(d_plain[0] / d_plain[1]), 10.0, places=4)
        self.assertAlmostEqual(float(d_clip[0] / d_clip[1]), 0.2 / (1 / np.sqrt(227)), places=3)
        np.testing.assert_allclose(np.linalg.norm(d_clip), 1.0, atol=1e-6)

    def test_flat_image_gives_no_descriptors(self):
        img = np.full((60, 60), 0.5, np.float32)
        _, ss = detection.harris_detect(img)
        kps = detection.Keypoints(np.array([30.0]), np.array([30.0]), np.array([1.6]), np.array([0]),
                                  np.array([0]), np.array([0.0]), np.array([30.0]), np.array([30.0]), np.array([1.0]))
        k2, d = description.sift_describe(kps, ss)
        self.assertEqual(len(k2), 0)
        self.assertEqual(d.shape, (0, 128))


if __name__ == "__main__":
    unittest.main()
