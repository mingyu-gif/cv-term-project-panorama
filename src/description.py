"""SIFT descriptor in NumPy.

Baseline = lecture 6, slides 86-91 (and assignment Section 2.2):
  1. a 16 x 16 square window around the key-point, at the selected scale (the Gaussian image of the
     key-point's octave/level, sample spacing 1 octave pixel); compute the gradient orientation
  2. a magnitude-weighted histogram of those orientations, each bin covering 10 degrees (36 bins);
     the dominant orientation is the peak bin (its centre)
  3. subtract the peak: the window is turned to that orientation (slide 88 shows the rotated patch)
     and every gradient orientation is taken relative to it
  4. a magnitude histogram with 45-degree bins (8 bins) for each of the 4 x 4 sub-regions (hard binning)
  5. the 16 x 8 = 128 values concatenated and normalised, f / ||f||
Optional E1b improvements, beyond the lecture (see src/sift_variants.py for citations):
  orient_gauss   orientation histogram from a Gaussian-weighted circular region, sigma = 1.5 x scale
                 (Lowe 2004, Sec. 5) instead of the plain 16 x 16 window
  orient_interp  parabolic interpolation of the orientation peak (Lowe 2004, Sec. 5)
  multi_orient   extra key-points for peaks >= 80 % of the maximum (Lowe 2004, Sec. 5)
  scale_window   window spacing proportional to the key-point scale inside the octave
  gauss_weight   Gaussian weighting of samples, sigma = half the window width (Lowe 2004, Sec. 6.1)
  trilinear      trilinear interpolation into position/orientation bins (Lowe 2004, Sec. 6.1)
  clip           clip normalised values at 0.2 and renormalise (Lowe 2004, Sec. 6.1)
  rootsift       L1 normalise then square root (Arandjelovic & Zisserman, CVPR 2012)
"""
import numpy as np

from .detection import Keypoints
from .imgproc import bilinear_sample

N_ORI_BINS = 36
WIN = 16          # window side in samples
CELLS = 4         # cells per side
DBINS = 8         # orientation bins per cell
TWO_PI = 2.0 * np.pi


def _hist36(ang, wgt, K):
    b = np.minimum((ang * (N_ORI_BINS / TWO_PI)).astype(np.int64), N_ORI_BINS - 1)
    flat = (np.arange(K)[:, None] * N_ORI_BINS + b).ravel()
    return np.bincount(flat, weights=wgt.ravel(), minlength=K * N_ORI_BINS).reshape(K, N_ORI_BINS)


def _orientation_histograms_window(kps, ss, idx, imp):
    """Lecture baseline: 36-bin magnitude histogram over the 16 x 16 window (not yet rotated)."""
    octv, lvl = int(kps.octave[idx[0]]), int(kps.level[idx[0]])
    gx, gy = ss.grad(octv, lvl)
    U, V = _sample_grid()
    if "scale_window" in imp:
        spacing = (ss.level_sigma(kps.level_f[idx]) / ss.sigma0)[:, None]
    else:
        spacing = np.ones((len(idx), 1))
    X = kps.xo[idx][:, None] + spacing * U[None]
    Y = kps.yo[idx][:, None] + spacing * V[None]
    sgx, valid = bilinear_sample(gx, X, Y)
    sgy, _ = bilinear_sample(gy, X, Y)
    mag = np.hypot(sgx, sgy) * valid
    ang = np.mod(np.arctan2(sgy, sgx), TWO_PI)
    return _hist36(ang, mag, len(idx))


def _orientation_histograms_gauss(kps, ss, idx):
    """E1b "orient_gauss" (Lowe 2004, Sec. 5): circular region of radius 3 x 1.5 sigma, samples
    weighted by magnitude and a Gaussian with sigma_w = 1.5 x the key-point scale."""
    octv, lvl = int(kps.octave[idx[0]]), int(kps.level[idx[0]])
    gx, gy = ss.grad(octv, lvl)
    H, W = gx.shape
    sig_w = 1.5 * ss.level_sigma(kps.level_f[idx])                # per key-point, octave pixels
    rad = np.maximum(1, np.round(3.0 * sig_w)).astype(np.int64)
    R = int(rad.max())
    d = np.arange(-R, R + 1)
    DX, DY = np.meshgrid(d, d)
    DX, DY = DX.ravel(), DY.ravel()
    cx = np.round(kps.xo[idx]).astype(np.int64)
    cy = np.round(kps.yo[idx]).astype(np.int64)
    px = cx[:, None] + DX[None]
    py = cy[:, None] + DY[None]
    inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    inside &= (DX[None] ** 2 + DY[None] ** 2) <= rad[:, None] ** 2
    pxc, pyc = np.clip(px, 0, W - 1), np.clip(py, 0, H - 1)
    gxs, gys = gx[pyc, pxc], gy[pyc, pxc]
    mag = np.hypot(gxs, gys)
    ang = np.mod(np.arctan2(gys, gxs), TWO_PI)
    wgt = mag * np.exp(-(DX[None] ** 2 + DY[None] ** 2) / (2.0 * sig_w[:, None] ** 2)) * inside
    return _hist36(ang, wgt, len(idx))


def assign_orientations(kps, ss, improvements=()):
    """Dominant orientation(s). Returns a new Keypoints with `angle` set (radians, [0, 2pi)).

    With "multi_orient" a key-point can be duplicated, one copy per accepted peak."""
    imp = set(improvements)
    if len(kps) == 0:
        out = kps.subset(np.zeros(0, np.int64))
        out.angle = np.zeros(0)
        return out
    groups = {}
    for i, key in enumerate(zip(kps.octave.tolist(), kps.level.tolist())):
        groups.setdefault(key, []).append(i)
    src_idx, angles = [], []
    for key, members in groups.items():
        idx = np.array(members)
        hist = (_orientation_histograms_gauss(kps, ss, idx) if "orient_gauss" in imp
                else _orientation_histograms_window(kps, ss, idx, imp))
        if "multi_orient" in imp:
            left, right = np.roll(hist, 1, axis=1), np.roll(hist, -1, axis=1)
            hmax = hist.max(axis=1, keepdims=True)
            peaks = (hist > left) & (hist > right) & (hist >= 0.8 * hmax) & (hmax > 0)
            # a histogram with a flat top has no strict peak: fall back to argmax
            none = ~peaks.any(axis=1)
            peaks[none, np.argmax(hist[none], axis=1)] = True
            kk, bb = np.nonzero(peaks)
        else:
            kk = np.arange(len(idx))
            bb = np.argmax(hist, axis=1)
        if "orient_interp" in imp:
            hl = hist[kk, (bb - 1) % N_ORI_BINS]
            hc = hist[kk, bb]
            hr = hist[kk, (bb + 1) % N_ORI_BINS]
            den = hl - 2 * hc + hr
            shift = np.where(np.abs(den) > 1e-12, 0.5 * (hl - hr) / np.where(den == 0, 1, den), 0.0)
            shift = np.clip(shift, -0.5, 0.5)
            ang = (bb + 0.5 + shift) * (TWO_PI / N_ORI_BINS)
        else:
            ang = (bb + 0.5) * (TWO_PI / N_ORI_BINS)      # centre of the peak bin
        src_idx.append(idx[kk])
        angles.append(np.mod(ang, TWO_PI))
    src_idx = np.concatenate(src_idx)
    angles = np.concatenate(angles)
    order = np.argsort(src_idx, kind="stable")              # keep the original key-point order
    out = kps.subset(src_idx[order])
    out.angle = angles[order]
    return out


def _sample_grid():
    o = np.arange(WIN, dtype=np.float64) - (WIN - 1) / 2.0     # -7.5 ... 7.5
    U, V = np.meshgrid(o, o)                                  # U: along x, V: along y
    return U.ravel(), V.ravel()


def _descriptor_group(kps, ss, idx, imp):
    octv, lvl = int(kps.octave[idx[0]]), int(kps.level[idx[0]])
    gx, gy = ss.grad(octv, lvl)
    U, V = _sample_grid()
    th = kps.angle[idx]
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    if "scale_window" in imp:
        spacing = (ss.level_sigma(kps.level_f[idx]) / ss.sigma0)[:, None]
    else:
        spacing = np.ones((len(idx), 1))
    X = kps.xo[idx][:, None] + spacing * (c * U[None] - s * V[None])
    Y = kps.yo[idx][:, None] + spacing * (s * U[None] + c * V[None])
    sgx, valid = bilinear_sample(gx, X, Y)
    sgy, _ = bilinear_sample(gy, X, Y)
    mag = np.hypot(sgx, sgy) * valid
    rel = np.mod(np.arctan2(sgy, sgx) - th[:, None], TWO_PI)    # orientation relative to the key-point
    if "gauss_weight" in imp:
        mag = mag * np.exp(-(U ** 2 + V ** 2) / (2.0 * (WIN / 2.0) ** 2))[None]
    K = len(idx)
    base = (np.arange(K) * (CELLS * CELLS * DBINS))[:, None]
    if "trilinear" in imp:
        cxf = (U + WIN / 2.0) / (WIN / CELLS) - 0.5             # cell centres at 0..3
        cyf = (V + WIN / 2.0) / (WIN / CELLS) - 0.5
        obf = rel * (DBINS / TWO_PI) - 0.5
        x0, y0 = np.floor(cxf).astype(np.int64), np.floor(cyf).astype(np.int64)
        o0 = np.floor(obf).astype(np.int64)
        fx, fy, fo = cxf - x0, cyf - y0, obf - o0
        flat_all, w_all = [], []
        for ddx in (0, 1):
            wx = fx if ddx else 1 - fx
            xi = x0 + ddx
            for ddy in (0, 1):
                wy = fy if ddy else 1 - fy
                yi = y0 + ddy
                okc = (xi >= 0) & (xi < CELLS) & (yi >= 0) & (yi < CELLS)
                for ddo in (0, 1):
                    wo = fo if ddo else 1 - fo
                    oi = np.mod(o0 + ddo, DBINS)
                    cell = (np.clip(yi, 0, CELLS - 1) * CELLS + np.clip(xi, 0, CELLS - 1))
                    flat_all.append((base + cell[None] * DBINS + oi).ravel())
                    w_all.append((mag * (wx * wy * okc)[None] * wo).ravel())
        flat = np.concatenate(flat_all)
        wts = np.concatenate(w_all)
    else:
        cx = np.minimum(((U + WIN / 2.0) // (WIN / CELLS)).astype(np.int64), CELLS - 1)
        cy = np.minimum(((V + WIN / 2.0) // (WIN / CELLS)).astype(np.int64), CELLS - 1)
        ob = np.minimum((rel * (DBINS / TWO_PI)).astype(np.int64), DBINS - 1)
        flat = (base + (cy * CELLS + cx)[None] * DBINS + ob).ravel()
        wts = mag.ravel()
    D = CELLS * CELLS * DBINS
    return np.bincount(flat, weights=wts, minlength=K * D).reshape(K, D)


def normalize_descriptors(desc, improvements=()):
    """Unit L2 length (+ optional clip at 0.2 / RootSIFT). Returns (desc, valid)."""
    imp = set(improvements)
    n = np.linalg.norm(desc, axis=1)
    valid = n > 1e-12
    desc = desc / np.where(valid, n, 1.0)[:, None]
    if "clip" in imp:
        desc = np.minimum(desc, 0.2)
        n = np.linalg.norm(desc, axis=1)
        desc = desc / np.where(n > 1e-12, n, 1.0)[:, None]
    if "rootsift" in imp:
        l1 = np.abs(desc).sum(axis=1)
        desc = np.sqrt(desc / np.where(l1 > 1e-12, l1, 1.0)[:, None])
    return desc.astype(np.float32), valid


def sift_describe(kps, ss, improvements=()):
    """Orientation + 128-D descriptors. Returns (Keypoints with angle, descriptors (K, 128) float32).

    Key-points whose window has no gradient at all (flat or fully outside) are dropped."""
    imp = set(improvements or ())
    kps = assign_orientations(kps, ss, imp)
    if len(kps) == 0:
        return kps, np.zeros((0, CELLS * CELLS * DBINS), np.float32)
    desc = np.zeros((len(kps), CELLS * CELLS * DBINS))
    groups = {}
    for i, key in enumerate(zip(kps.octave.tolist(), kps.level.tolist())):
        groups.setdefault(key, []).append(i)
    for members in groups.values():
        idx = np.array(members)
        for start in range(0, len(idx), 4096):            # bound memory for very many key-points
            part = idx[start:start + 4096]
            desc[part] = _descriptor_group(kps, ss, part, imp)
    desc, valid = normalize_descriptors(desc, imp)
    if not valid.all():
        keep = np.nonzero(valid)[0]
        kps, desc = kps.subset(keep), desc[keep]
    return kps, desc
