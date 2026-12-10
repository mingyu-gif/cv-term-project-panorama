"""Hand-marked check points (assignment Section 2.3).

File format (exactly as in the assignment): {"0-1": [[x, y, x', y'], ...], "1-2": [...], ...}
with (x, y) in frame_000.jpg and (x', y') in frame_001.jpg, pixel coordinates of the EXTRACTED
frames. Keys starting with "_" are ignored by the loader (only the synthetic workspace uses them).
Metadata written by the annotation tool goes to a sidecar file <name>.meta.json.

Optional E9 near/far file: {"0-1": {"near": [[x, y, x', y'], ...], "far": [...]}, ...}.
"""
import json
from pathlib import Path

import numpy as np

from .homography import dlt, reprojection_errors


def pair_key(i, j=None):
    return f"{i}-{i + 1 if j is None else j}"


def load(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: np.asarray(v, np.float64).reshape(-1, 4) for k, v in raw.items()
            if not str(k).startswith("_") and not isinstance(v, dict)}


def load_nearfar(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        if str(k).startswith("_") or not isinstance(v, dict):
            continue
        out[k] = {lab: np.asarray(pts, np.float64).reshape(-1, 4) for lab, pts in v.items()}
    return out


def validate(cp, sizes, pairs, n_points=5, min_spread_px=20.0):
    """Problems found in a check-point dict. sizes: list of (w, h); pairs: list of 'i-j' keys."""
    issues = []
    if cp is None:
        return ["file not found"]
    for key in pairs:
        if key not in cp:
            issues.append(f"{key}: missing")
            continue
        pts = cp[key]
        i, j = (int(t) for t in key.split("-"))
        if len(pts) < n_points:
            issues.append(f"{key}: {len(pts)} points (need {n_points})")
        for k, (x, y, x2, y2) in enumerate(pts):
            for (u, v, idx) in ((x, y, i), (x2, y2, j)):
                w, h = sizes[idx]
                if not (0 <= u <= w - 1 and 0 <= v <= h - 1):
                    issues.append(f"{key}: point {k} ({u:.1f}, {v:.1f}) outside frame {idx} ({w}x{h})")
        if len(pts) >= 2:
            for side, sl in (("first", slice(0, 2)), ("second", slice(2, 4))):
                p = pts[:, sl]
                d = np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(len(p)) * 1e9
                if d.min() < 3.0:
                    issues.append(f"{key}: two points closer than 3 px in the {side} frame")
                if np.ptp(p[:, 0]) < min_spread_px and np.ptp(p[:, 1]) < min_spread_px:
                    issues.append(f"{key}: points not spread out in the {side} frame")
    return issues


def spread_ratio(p):
    """Smaller / larger singular value of the centred points: ~0 = all on one line, 1 = evenly spread."""
    p = np.asarray(p, np.float64)
    sv = np.linalg.svd(p - p.mean(axis=0), compute_uv=False)
    return float(sv[1] / sv[0]) if sv[0] > 0 else 0.0


def outlier_points(pts, abs_px=6.0, rel=3.0):
    """Indices of points whose residual under the point-only homography is both > abs_px and > rel x the
    median residual - the pattern of a point clicked on a different physical spot. Evenly spread residuals
    of a few px (click precision, slight parallax) are not flagged."""
    H, info = manual_homography(pts)
    if H is None or len(pts) < 5:
        return []
    r = np.asarray(info["fit_residual_px"])
    med = float(np.median(r))
    return [int(i) for i in np.nonzero((r > abs_px) & (r > rel * max(med, 1e-9)))[0]]


def warnings(cp, pairs):
    """Non-blocking advice about how well the hand-marked points can define a reference homography."""
    out = []
    for key in pairs:
        if cp is None or key not in cp or len(cp[key]) < 4:
            continue
        pts = cp[key]
        for side, sl in (("first", slice(0, 2)), ("second", slice(2, 4))):
            if spread_ratio(pts[:, sl]) < 0.2:
                out.append(f"{key}: the points lie almost on one line in the {side} frame - spread them over the overlap")
        if len(pts) <= 5:                      # with 5 points one collinear triple already weakens the fit
            tr = collinear_triples(pts[:, :2])
            if tr:
                out.append(f"{key}: points {[t + 1 for t in tr[0]]} are nearly on one line - move one of them")
        for i in outlier_points(pts):
            out.append(f"{key}: point {i + 1} does not agree with the others - check that it marks the same "
                       f"physical spot in both frames")
    return out


def errors(H, pts):
    """Per-point reprojection error ||pi(H (x, y)) - (x', y')|| (assignment definition)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 4)
    if H is None:
        return np.full(len(pts), np.nan)
    return reprojection_errors(H, pts[:, :2], pts[:, 2:])


def manual_homography(pts, normalize=True):
    """Reference H fitted to the hand-marked points alone (independent of the matcher).

    Returns (H, info). Quality indicators:
      fit_residual_mean_px / max - residuals of the least-squares fit to all points (with 5 points
                                   there are 2 redundant equations; a mis-clicked point shows up here)
      loo_error_px / loo_median_px - each point predicted from the others. With 5 points every
                                   leave-one-out fit is a minimal 4-point fit, which is unstable when
                                   3 of the remaining points are nearly collinear - read it with care.
    """
    pts = np.asarray(pts, np.float64).reshape(-1, 4)
    info = {"n_points": len(pts)}
    if len(pts) < 4:
        return None, info
    H = dlt(pts[:, :2], pts[:, 2:], normalize)
    if H is not None:
        r = errors(H, pts)
        info["fit_residual_px"] = r.tolist()
        info["fit_residual_mean_px"] = float(np.mean(r))
        info["fit_residual_max_px"] = float(np.max(r))
    loo = []
    if len(pts) >= 5:
        for k in range(len(pts)):
            rest = np.delete(pts, k, axis=0)
            Hk = dlt(rest[:, :2], rest[:, 2:], normalize)
            loo.append(float(errors(Hk, pts[k:k + 1])[0]) if Hk is not None else float("nan"))
    info["loo_error_px"] = loo
    info["loo_median_px"] = float(np.nanmedian(loo)) if loo else None
    return H, info


def collinear_triples(p, rel=0.02):
    """Index triples of points that are nearly on one line (triangle area < rel * extent^2)."""
    p = np.asarray(p, np.float64)
    ext = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), 1e-9)
    out = []
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a2 = abs((p[j, 0] - p[i, 0]) * (p[k, 1] - p[i, 1]) - (p[j, 1] - p[i, 1]) * (p[k, 0] - p[i, 0]))
                if 0.5 * a2 < rel * ext ** 2:
                    out.append((i, j, k))
    return out
