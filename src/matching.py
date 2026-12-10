"""Nearest-neighbour matching with Lowe's ratio test, NumPy only.

match_descriptors returns (K, 2) integer index pairs (i into A, j into B), the format that
test_pairs.correct_matches expects. Distances are Euclidean. The N x M distance matrix is built in
row chunks so memory stays bounded for many key-points.

Edge cases (documented in ASSUMPTIONS.md)
  * either set empty                -> no matches
  * ratio test with fewer than 2 descriptors in B -> no matches (the second neighbour is undefined)
  * exact ties: argmin returns the lowest index; with d1 == d2 the strict test d1 < r * d2 fails
    for r < 1, so ambiguous matches are rejected
"""
import numpy as np


def parse_ratio(ratio):
    """'off' / None / 0 -> None (plain nearest neighbour); otherwise a float in (0, 1]."""
    if ratio is None:
        return None
    if isinstance(ratio, str):
        if ratio.lower() in ("off", "none", "nn"):
            return None
        ratio = float(ratio)
    ratio = float(ratio)
    return None if ratio <= 0 else ratio


def match_descriptors(desc_a, desc_b, ratio=0.75, chunk=2048, return_dist=False):
    """Match every descriptor of A to its nearest neighbour in B, keeping it if d1 < ratio * d2.

    Returns matches (K, 2) int64 and, if return_dist, (d1, d2) arrays of length K (d2 = inf when B
    has a single descriptor)."""
    r = parse_ratio(ratio)
    A = np.asarray(desc_a, np.float32)
    B = np.asarray(desc_b, np.float32)
    empty = np.zeros((0, 2), np.int64)
    if len(A) == 0 or len(B) == 0 or (r is not None and len(B) < 2):
        return (empty, np.zeros(0), np.zeros(0)) if return_dist else empty
    bb = np.einsum("ij,ij->i", B, B)
    out_i, out_j, out_d1, out_d2 = [], [], [], []
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]
        aa = np.einsum("ij,ij->i", a, a)
        d2 = aa[:, None] + bb[None, :] - 2.0 * (a @ B.T)
        np.maximum(d2, 0.0, out=d2)
        rows = np.arange(len(a))
        nn1 = np.argmin(d2, axis=1)
        best = d2[rows, nn1].copy()
        if len(B) >= 2:
            d2[rows, nn1] = np.inf
            nn2 = np.argmin(d2, axis=1)
            second = d2[rows, nn2]
        else:
            second = np.full(len(a), np.inf)
        d1 = np.sqrt(best)
        dd2 = np.sqrt(second)
        keep = np.ones(len(a), bool) if r is None else d1 < r * dd2
        out_i.append(s + rows[keep])
        out_j.append(nn1[keep])
        out_d1.append(d1[keep])
        out_d2.append(dd2[keep])
    m = np.stack([np.concatenate(out_i), np.concatenate(out_j)], axis=1).astype(np.int64)
    if return_dist:
        return m, np.concatenate(out_d1), np.concatenate(out_d2)
    return m
