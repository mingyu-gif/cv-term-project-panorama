"""Chaining pairwise homographies into one reference frame.

pairwise[i] is H_{i -> i+1} (frame i to frame i+1). For a reference r:
  j < r : H_{j -> r} = H_{r-1 -> r} ... H_{j+1 -> j+2} H_{j -> j+1}
  j > r : H_{j -> r} = H_{j-1 -> r} inv(H_{j-1 -> j})
A missing link (None) cuts the chain: frames beyond it cannot be placed and get None.
"""
import numpy as np

from .homography import normalize_H, is_valid_H


def resolve_reference(spec, n):
    """'first' -> 0, 'middle' -> floor((n - 1) / 2), 'last' -> n - 1, or an explicit index."""
    if isinstance(spec, str):
        s = spec.lower()
        if s == "first":
            return 0
        if s == "middle":
            return (n - 1) // 2
        if s == "last":
            return n - 1
        spec = int(s)
    r = int(spec)
    if not 0 <= r < n:
        raise ValueError(f"reference index {r} outside 0..{n - 1}")
    return r


def chain_to_reference(pairwise, ref):
    """List of n matrices H_{j -> ref} (identity for ref, None where the chain is broken)."""
    n = len(pairwise) + 1
    out = [None] * n
    out[ref] = np.eye(3)
    for j in range(ref - 1, -1, -1):
        Hp = pairwise[j]
        if out[j + 1] is None or not is_valid_H(Hp):
            break
        out[j] = normalize_H(out[j + 1] @ np.asarray(Hp, np.float64))
    for j in range(ref + 1, n):
        Hp = pairwise[j - 1]
        if out[j - 1] is None or not is_valid_H(Hp):
            break
        out[j] = normalize_H(out[j - 1] @ np.linalg.inv(np.asarray(Hp, np.float64)))
    return out


def chain_between(pairwise, i, j):
    """H_{i -> j} from adjacent homographies (works for i < j and i > j)."""
    H = np.eye(3)
    if i <= j:
        for k in range(i, j):
            H = np.asarray(pairwise[k], np.float64) @ H
    else:
        for k in range(i - 1, j - 1, -1):
            H = np.linalg.inv(np.asarray(pairwise[k], np.float64)) @ H
    return normalize_H(H)
