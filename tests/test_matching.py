import unittest

import numpy as np

from tests.helpers import ROOT  # noqa: F401
from src.matching import match_descriptors, parse_ratio


class TestMatching(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.A = rng.random((50, 128)).astype(np.float32)
        self.A /= np.linalg.norm(self.A, axis=1, keepdims=True)

    def test_identity(self):
        perm = np.random.default_rng(1).permutation(50)
        B = self.A[perm]
        m = match_descriptors(self.A, B, 0.75)
        self.assertEqual(m.shape, (50, 2))
        np.testing.assert_array_equal(perm[m[:, 1]], m[:, 0])

    def test_ratio_test_known_example(self):
        A = np.array([[0.0, 0.0], [10.0, 0.0]], np.float32)
        B = np.array([[1.0, 0.0], [0.0, 1.2], [10.0, 5.0], [10.0, 5.5]], np.float32)
        # A0: d1 = 1, d2 = 1.2 -> ratio 0.83 ; A1: d1 = 5, d2 = 5.5 -> 0.91
        self.assertEqual(len(match_descriptors(A, B, 0.6)), 0)
        np.testing.assert_array_equal(match_descriptors(A, B, 0.9), [[0, 0]])
        np.testing.assert_array_equal(match_descriptors(A, B, 0.95), [[0, 0], [1, 2]])
        np.testing.assert_array_equal(match_descriptors(A, B, "off"), [[0, 0], [1, 2]])

    def test_empty_and_insufficient(self):
        e = np.zeros((0, 128), np.float32)
        self.assertEqual(match_descriptors(e, self.A).shape, (0, 2))
        self.assertEqual(match_descriptors(self.A, e).shape, (0, 2))
        one = self.A[:1]
        self.assertEqual(match_descriptors(self.A, one, 0.75).shape, (0, 2))   # no 2nd neighbour
        self.assertEqual(match_descriptors(self.A, one, None).shape, (50, 2))  # plain NN still works

    def test_ties_are_rejected_and_deterministic(self):
        A = np.array([[0.0, 0.0]], np.float32)
        B = np.array([[1.0, 0.0], [-1.0, 0.0]], np.float32)
        self.assertEqual(len(match_descriptors(A, B, 0.99)), 0)
        np.testing.assert_array_equal(match_descriptors(A, B, None), [[0, 0]])  # lowest index

    def test_chunking_equals_single_block(self):
        rng = np.random.default_rng(2)
        B = rng.random((70, 128)).astype(np.float32)
        m1, d1, _ = match_descriptors(self.A, B, 0.9, chunk=7, return_dist=True)
        m2, d2, _ = match_descriptors(self.A, B, 0.9, chunk=4096, return_dist=True)
        np.testing.assert_array_equal(m1, m2)
        np.testing.assert_allclose(d1, d2, rtol=1e-5)

    def test_parse_ratio(self):
        self.assertIsNone(parse_ratio("off"))
        self.assertIsNone(parse_ratio(None))
        self.assertEqual(parse_ratio("0.6"), 0.6)


if __name__ == "__main__":
    unittest.main()
