"""Shared synthetic images for the tests (not project data)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.synthetic import make_texture  # noqa: E402

_cache = {}


def texture_gray(w=480, h=360, seed=0):
    key = (w, h, seed)
    if key not in _cache:
        rgb = make_texture(w, h, seed)
        _cache[key] = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    return _cache[key]


def texture_u8(w=480, h=360, seed=0):
    return np.clip(texture_gray(w, h, seed) * 255 + 0.5, 0, 255).astype(np.uint8)


def random_homography(rng, w=640, h=480, strength=0.05):
    """A moderate random homography around the image centre."""
    c = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    a = rng.uniform(-0.3, 0.3)
    A = np.array([[np.cos(a) * (1 + rng.uniform(-0.2, 0.2)), -np.sin(a), rng.uniform(-40, 40)],
                  [np.sin(a), np.cos(a) * (1 + rng.uniform(-0.2, 0.2)), rng.uniform(-40, 40)],
                  [rng.uniform(-1, 1) * strength / w, rng.uniform(-1, 1) * strength / h, 1.0]])
    H = np.linalg.inv(c) @ A @ c
    return H / H[2, 2]
