"""Homography estimation: DLT (A h = 0, h = eigenvector of A^T A, lecture 7) and RANSAC, NumPy only.

Direction convention used everywhere: H maps a point of the FIRST image of a pair to the SECOND,
p2 ~ H p1, with p = (x, y, 1) in pixel coordinates (pixel centres at integers). For an adjacent
frame pair (i, i+1), H_i = H_{i -> i+1}.

Reprojection error (assignment, check points): ||pi(H p1) - p2|| in pixels of the second image.
RANSAC uses the same one-sided error for the inlier test (error < tau).
"""
import numpy as np


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def to_h(pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return np.c_[pts, np.ones(len(pts))]


def project(H, pts, return_w=False, positive_only=False):
    """Apply H to (N, 2) points.

    The mapping is invariant to the sign of H, so by default only |w| ~ 0 is undefined (NaN).
    With positive_only=True (used by warping with a sign-normalised H, see orient_H) points with
    w <= 0, i.e. behind the reference plane, are also NaN."""
    q = to_h(pts) @ np.asarray(H, np.float64).T
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / w[:, None]
    bad = (w <= 1e-12) if positive_only else (np.abs(w) <= 1e-12)
    out[bad] = np.nan
    return (out, w) if return_w else out


def reprojection_errors(H, src, dst):
    """Forward distances ||pi(H src) - dst||; inf where the projection is undefined."""
    p = project(H, src)
    e = np.linalg.norm(p - np.asarray(dst, np.float64).reshape(-1, 2), axis=1)
    e[~np.isfinite(e)] = np.inf
    return e


def normalize_H(H):
    """Scale so that H[2,2] = 1 when possible, otherwise unit Frobenius norm."""
    H = np.asarray(H, np.float64)
    if abs(H[2, 2]) > 1e-12:
        return H / H[2, 2]
    return H / np.linalg.norm(H)


def orient_H(H, src_point=None):
    """Fix the overall sign of H so that det(H) > 0.

    H and -H are the same mapping, but 'in front of / behind the reference plane' needs a sign.
    The physically scaled homography has a positive determinant: det(K R K^-1) = 1 for a rotation,
    and det = det(R)(1 + n^T R^T t / d) > 0 for a plane seen from the same side by both cameras.
    After this, a point with w <= 0 lies behind the reference plane and has no image on it.
    (`src_point` is accepted for backward compatibility and ignored.)"""
    H = np.asarray(H, np.float64)
    return -H if np.linalg.det(H) < 0 else H


def is_valid_H(H, cond_max=1e12):
    if H is None:
        return False
    H = np.asarray(H, np.float64)
    if not np.all(np.isfinite(H)):
        return False
    try:
        return np.linalg.cond(H) < cond_max
    except np.linalg.LinAlgError:
        return False


# --------------------------------------------------------------------------------------------
# DLT
# --------------------------------------------------------------------------------------------
def normalization_transform(pts):
    """Hartley normalisation: centroid to the origin, mean distance sqrt(2)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / d if d > 1e-12 else 1.0
    return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])


def dlt_matrix(src, dst):
    """The 2N x 9 matrix A of A h = 0 (two rows per correspondence)."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    n = len(src)
    A = np.zeros((2 * n, 9))
    A[0::2, 0], A[0::2, 1], A[0::2, 2] = -x, -y, -1
    A[0::2, 6], A[0::2, 7], A[0::2, 8] = u * x, u * y, u
    A[1::2, 3], A[1::2, 4], A[1::2, 5] = -x, -y, -1
    A[1::2, 6], A[1::2, 7], A[1::2, 8] = v * x, v * y, v
    return A


def solve_Ah0(AtA):
    """h = eigenvector of A^T A with the smallest eigenvalue (lecture 7, slides 41 and 55).

    Works on one (9, 9) matrix or a batch (B, 9, 9); numpy.linalg.eigh returns ascending eigenvalues.
    (Mathematically the same as the right singular vector of A for its smallest singular value.)"""
    w, V = np.linalg.eigh(AtA)
    return V[..., :, 0], w


def dlt(src, dst, normalize=True, return_info=False):
    """Homography from >= 4 correspondences by solving A h = 0 (h = eigenvector of A^T A with the
    smallest eigenvalue, as in the lecture).

    With normalize=True the points are first normalised (Hartley) and H is de-normalised with
    H = T2^-1 H_n T1 (assignment hint on the scale of the columns of A). Returns None for fewer than
    4 points or a non-finite/singular result."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    info = {"n": len(src)}
    if len(src) < 4:
        return (None, info) if return_info else None
    if normalize:
        T1, T2 = normalization_transform(src), normalization_transform(dst)
        s_n = (to_h(src) @ T1.T)[:, :2]
        d_n = (to_h(dst) @ T2.T)[:, :2]
    else:
        s_n, d_n = src, dst
    A = dlt_matrix(s_n, d_n)
    try:
        h, ev = solve_Ah0(A.T @ A)
    except np.linalg.LinAlgError:
        return (None, info) if return_info else None
    Hn = h.reshape(3, 3)
    H = np.linalg.inv(T2) @ Hn @ T1 if normalize else Hn
    info["eigenvalues_AtA"] = ev
    # conditioning of the solution: largest / second-smallest eigenvalue of A^T A
    info["cond_AtA"] = float(ev[-1] / ev[1]) if ev[1] > 0 else float("inf")
    if not is_valid_H(H):
        return (None, info) if return_info else None
    H = normalize_H(H)
    return (H, info) if return_info else H


def dlt_batch(src, dst, normalize=True):
    """DLT for B minimal samples at once: src, dst (B, 4, 2) -> (B, 3, 3) (NaN where it fails)."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    B, n, _ = src.shape
    if normalize:
        def norm_T(p):
            c = p.mean(axis=1)
            d = np.sqrt(((p - c[:, None]) ** 2).sum(axis=2)).mean(axis=1)
            s = np.where(d > 1e-12, np.sqrt(2.0) / np.where(d > 1e-12, d, 1.0), 1.0)
            T = np.zeros((B, 3, 3))
            T[:, 0, 0] = s
            T[:, 1, 1] = s
            T[:, 0, 2] = -s * c[:, 0]
            T[:, 1, 2] = -s * c[:, 1]
            T[:, 2, 2] = 1.0
            return T
        T1, T2 = norm_T(src), norm_T(dst)
        s_n = np.einsum("bij,bnj->bni", T1[:, :2, :2], src) + T1[:, None, :2, 2]
        d_n = np.einsum("bij,bnj->bni", T2[:, :2, :2], dst) + T2[:, None, :2, 2]
    else:
        s_n, d_n = src, dst
    x, y = s_n[..., 0], s_n[..., 1]
    u, v = d_n[..., 0], d_n[..., 1]
    A = np.zeros((B, 2 * n, 9))
    A[:, 0::2, 0], A[:, 0::2, 1], A[:, 0::2, 2] = -x, -y, -1
    A[:, 0::2, 6], A[:, 0::2, 7], A[:, 0::2, 8] = u * x, u * y, u
    A[:, 1::2, 3], A[:, 1::2, 4], A[:, 1::2, 5] = -x, -y, -1
    A[:, 1::2, 6], A[:, 1::2, 7], A[:, 1::2, 8] = v * x, v * y, v
    h, _ = solve_Ah0(np.einsum("bki,bkj->bij", A, A))      # A^T A per sample
    Hn = h.reshape(B, 3, 3)
    if normalize:
        H = np.linalg.inv(T2) @ Hn @ T1
    else:
        H = Hn
    h22 = H[:, 2, 2]
    scale = np.where(np.abs(h22) > 1e-12, h22, np.linalg.norm(H.reshape(B, -1), axis=1))
    H = H / scale[:, None, None]
    bad = ~np.all(np.isfinite(H.reshape(B, -1)), axis=1)
    H[bad] = np.nan
    return H


def degenerate_samples(pts, rel_eps=1e-3):
    """(B, 4, 2) -> bool (B,): any two points (nearly) equal or any three (nearly) collinear.

    Triangle areas are compared with rel_eps times the squared extent of the sample."""
    p = np.asarray(pts, np.float64)
    ext = (p.max(axis=1) - p.min(axis=1)).max(axis=1)
    scale2 = np.maximum(ext, 1e-12) ** 2
    bad = ext < 1e-9
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b, c = p[:, i], p[:, j], p[:, k]
        area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        bad |= area2 < rel_eps * scale2
    return bad


# --------------------------------------------------------------------------------------------
# RANSAC
# --------------------------------------------------------------------------------------------
def required_iterations(w, p=0.99, s=4):
    """N = ceil(log(1 - p) / log(1 - w^s)): iterations so that with probability p at least one
    sample of s matches is all inliers, for inlier ratio w.

    Exceptions: w <= 0 -> inf (no all-inlier sample can exist); w >= 1 -> 1; w^s so small that
    log(1 - w^s) rounds to 0 -> inf."""
    w = float(w)
    if not np.isfinite(w) or w <= 0:
        return float("inf")
    if w >= 1:
        return 1
    denom = np.log1p(-(w ** s))
    if denom == 0:
        return float("inf")
    return int(max(1, np.ceil(np.log1p(-p) / denom)))


def draw_samples(rng, n, n_iter, k=4):
    """n_iter rows of k distinct indices in [0, n), reproducible for a given generator."""
    idx = rng.integers(0, n, size=(n_iter, k))
    for _ in range(100):
        s = np.sort(idx, axis=1)
        dup = np.any(s[:, 1:] == s[:, :-1], axis=1)
        if not dup.any():
            break
        idx[dup] = rng.integers(0, n, size=(int(dup.sum()), k))
    return idx


def ransac_homography(src, dst, n_iter=1000, tau=3.0, refit=True, normalize=True, seed=0,
                      batch=256, keep_trace=False, check_degenerate=True):
    """4-point RANSAC with the DLT.

    Each iteration draws 4 distinct matches; degenerate samples (duplicates/collinear triples in
    either image) still count as an iteration but produce no model. The model with the most
    inliers (error < tau) wins (lecture 7); on a tie the earlier iteration is kept. If refit, H is
    re-estimated by the DLT on all inliers of the best model (one refit, assignment hint: "the four
    matches chosen by RANSAC are the best sample, not the best homography") and its inliers are
    recomputed.

    Returns a dict with H (final), H_sample (best 4-point model), inlier masks, counts and the
    iteration at which the best sample was found."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    N = len(src)
    res = {"n_matches": N, "n_iter": int(n_iter), "tau": float(tau), "refit": bool(refit),
           "normalize": bool(normalize), "seed": seed, "H": None, "H_sample": None,
           "inliers": np.zeros(N, bool), "inliers_sample": np.zeros(N, bool), "n_inliers": 0,
           "n_inliers_sample": 0, "best_iter": None, "best_sample": None, "n_degenerate": 0,
           "degenerate_check": bool(check_degenerate), "status": "ok"}
    if N < 4:
        res["status"] = "insufficient_matches"
        return res
    rng = np.random.default_rng(seed)
    samples = draw_samples(rng, N, int(n_iter))
    best_cnt, best_it, best_H = -1, None, None
    trace = np.zeros(int(n_iter), np.int64) if keep_trace else None
    src_h = to_h(src)
    for b0 in range(0, int(n_iter), batch):
        S = samples[b0:b0 + batch]
        ps, pd = src[S], dst[S]
        degen = degenerate_samples(ps) | degenerate_samples(pd)
        res["n_degenerate"] += int(degen.sum())          # degenerate samples drawn (counted either way)
        if not check_degenerate:                         # E4 ablation: fit them anyway
            degen = np.zeros(len(S), bool)
        Hb = np.full((len(S), 3, 3), np.nan)
        ok = ~degen
        if ok.any():
            Hb[ok] = dlt_batch(ps[ok], pd[ok], normalize)
        finite = np.all(np.isfinite(Hb.reshape(len(S), -1)), axis=1)
        q = np.einsum("bij,nj->bni", np.where(finite[:, None, None], Hb, 0.0), src_h)
        w = q[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.hypot(q[..., 0] / w - dst[None, :, 0], q[..., 1] / w - dst[None, :, 1])
        err[~np.isfinite(err) | (np.abs(w) <= 1e-12)] = np.inf
        err[~finite] = np.inf
        inl = err < tau
        cnt = inl.sum(axis=1)
        for k in range(len(S)):
            if not finite[k]:
                if keep_trace:
                    trace[b0 + k] = max(best_cnt, 0)
                continue
            if cnt[k] > best_cnt:
                best_cnt, best_it, best_H = int(cnt[k]), b0 + k, Hb[k].copy()
            if keep_trace:
                trace[b0 + k] = best_cnt
    if best_H is None:
        res["status"] = "no_valid_model"
        return res
    e_s = reprojection_errors(best_H, src, dst)
    inl_s = e_s < tau
    res.update(H_sample=normalize_H(best_H), inliers_sample=inl_s, n_inliers_sample=int(inl_s.sum()),
               best_iter=int(best_it), best_sample=samples[best_it].tolist())
    H, inl = res["H_sample"], inl_s
    if refit:
        if inl_s.sum() >= 4:
            Hr = dlt(src[inl_s], dst[inl_s], normalize)
            if Hr is not None:
                H = Hr
                inl = reprojection_errors(H, src, dst) < tau
            else:
                res["status"] = "refit_failed_kept_sample_model"
    res.update(H=H, inliers=inl, n_inliers=int(inl.sum()))
    if keep_trace:
        res["trace"] = trace
    return res
