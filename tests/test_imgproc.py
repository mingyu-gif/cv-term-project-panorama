import unittest

import numpy as np

from tests.helpers import texture_gray  # noqa: F401  (sets sys.path)
from src import imgproc


class TestFilters(unittest.TestCase):
    def test_kernel_normalised_and_symmetric(self):
        for s in (0.5, 1.0, 1.6, 3.2):
            k = imgproc.gaussian_kernel1d(s)
            self.assertAlmostEqual(float(k.sum()), 1.0, places=5)
            np.testing.assert_allclose(k, k[::-1])

    def test_impulse_response_is_kernel(self):
        img = np.zeros((41, 41), np.float32)
        img[20, 20] = 1.0
        out = imgproc.gaussian_blur(img, 2.0)
        k = imgproc.gaussian_kernel1d(2.0)
        r = len(k) // 2
        np.testing.assert_allclose(out[20 - r:21 + r, 20 - r:21 + r], np.outer(k, k), atol=1e-6)

    def test_separable_equals_direct_2d(self):
        rng = np.random.default_rng(0)
        img = rng.random((30, 40)).astype(np.float32)
        k = imgproc.gaussian_kernel1d(1.3)
        r = len(k) // 2
        p = np.pad(img, r, mode="reflect")
        k2 = np.outer(k, k)
        direct = np.zeros_like(img)
        for dy in range(2 * r + 1):
            for dx in range(2 * r + 1):
                direct += k2[dy, dx] * p[dy:dy + 30, dx:dx + 40]
        np.testing.assert_allclose(imgproc.gaussian_blur(img, 1.3), direct, atol=1e-5)

    def test_gradients_of_ramp(self):
        y, x = np.mgrid[0:20, 0:30].astype(np.float32)
        gx, gy = imgproc.gradients(2 * x + 3 * y)
        np.testing.assert_allclose(gx, 2.0, atol=1e-5)
        np.testing.assert_allclose(gy, 3.0, atol=1e-5)

    def test_sobel_of_ramp(self):
        y, x = np.mgrid[0:20, 0:30].astype(np.float32)
        gx, gy = imgproc.sobel(2 * x + 3 * y)
        np.testing.assert_allclose(gx[1:-1, 1:-1], 2.0, atol=1e-5)
        np.testing.assert_allclose(gy[1:-1, 1:-1], 3.0, atol=1e-5)

    def test_max_filter_and_erosion(self):
        rng = np.random.default_rng(1)
        img = rng.random((15, 17))
        m = imgproc.max_filter(img, 3)
        p = np.pad(img, 1, mode="constant", constant_values=-np.inf)
        ref = np.max([p[dy:dy + 15, dx:dx + 17] for dy in range(3) for dx in range(3)], axis=0)
        np.testing.assert_array_equal(m, ref)
        mask = np.zeros((10, 10), bool)
        mask[2:8, 2:8] = True
        e = imgproc.min_filter_bool(mask, 3)
        self.assertEqual(int(e.sum()), 16)

    def test_bilinear_exact_on_linear_function(self):
        y, x = np.mgrid[0:20, 0:30].astype(np.float32)
        img = 0.5 * x - 0.25 * y + 3
        xs = np.array([0.0, 3.3, 28.9, 29.0, 10.5])
        ys = np.array([0.0, 7.7, 18.2, 19.0, 0.5])
        v, valid = imgproc.bilinear_sample(img, xs, ys)
        np.testing.assert_allclose(v, 0.5 * xs - 0.25 * ys + 3, atol=1e-5)
        self.assertTrue(valid.all())
        _, valid = imgproc.bilinear_sample(img, np.array([-0.1, 29.1]), np.array([1.0, 1.0]))
        self.assertFalse(valid.any())

    def test_upsample_keeps_original_samples(self):
        img = texture_gray(40, 30)
        up = imgproc.upsample2x(img)
        self.assertEqual(up.shape, (59, 79))
        np.testing.assert_allclose(up[::2, ::2], img, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
