"""Alpha blending over the overlap region (assignment Section 2.2 / E6), NumPy only.

For two warped frames with validity masks M1, M2 and canvas centres c1, c2 (the projected frame
centres), let u = (c2 - c1)/|c2 - c1| be the stitching direction. Each overlap pixel p gets
  t = (p - c1) . u          (position along the stitching direction)
  s = (p - c1) . u_perp     (line index across it, 1-px bins)
On each line s the overlap spans [t_lo(s), t_hi(s)]; its middle is t_mid(s). With band width b:
  b = 0        alpha = 1 if t < t_mid else 0            (hard seam: each pixel from one frame)
  b > 0        alpha = clip(0.5 - (t - t_mid) / b, 0, 1) (linear 1 -> 0 across a band centred at
                                                         the middle of the overlap, clipped to it)
  b = "whole"  alpha = (t_hi - t) / (t_hi - t_lo)          (1 -> 0 across the whole overlap)
and the result is alpha * I1 + (1 - alpha) * I2 in the overlap, I1 or I2 alone elsewhere.
Several frames are composited in sequence: I1 is the composite so far, I2 the next frame, and c1 the
centre of the previous frame.
"""
import numpy as np

from .imgproc import gradients


def parse_band(band):
    if isinstance(band, str):
        if band.lower() in ("whole", "full", "all"):
            return "whole"
        band = float(band)
    band = float(band)
    if band < 0:
        raise ValueError("band width must be >= 0")
    return band


def band_alpha(ov, c1, c2, band):
    """Alpha (float32, same shape as ov, 0 outside) and t - t_mid (NaN outside) for overlap mask ov.

    c1, c2 are (x, y) in the coordinates of the `ov` array."""
    band = parse_band(band)
    alpha = np.zeros(ov.shape, np.float32)
    dmid = np.full(ov.shape, np.nan, np.float32)
    ys, xs = np.nonzero(ov)
    if len(xs) == 0:
        return alpha, dmid
    u = np.asarray(c2, np.float64) - np.asarray(c1, np.float64)
    L = np.hypot(u[0], u[1])
    u = u / L if L > 1e-9 else np.array([1.0, 0.0])
    perp = np.array([-u[1], u[0]])
    dx, dy = xs - c1[0], ys - c1[1]
    t = dx * u[0] + dy * u[1]
    sb = np.round(dx * perp[0] + dy * perp[1]).astype(np.int64)
    order = np.argsort(sb, kind="stable")
    sbs, ts = sb[order], t[order]
    starts = np.r_[0, np.nonzero(np.diff(sbs))[0] + 1]
    tlo = np.minimum.reduceat(ts, starts)
    thi = np.maximum.reduceat(ts, starts)
    grp = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(ts)]))
    lo, hi = np.empty_like(t), np.empty_like(t)
    lo[order], hi[order] = tlo[grp], thi[grp]
    mid = 0.5 * (lo + hi)
    if band == "whole":
        width = hi - lo
        a = np.where(width > 1e-9, (hi - t) / np.where(width > 1e-9, width, 1.0), 0.5)
    elif band == 0:
        a = (t < mid).astype(np.float64)
    else:
        a = np.clip(0.5 - (t - mid) / band, 0.0, 1.0)
    alpha[ys, xs] = a
    dmid[ys, xs] = t - mid
    return alpha, dmid


def _region(warped_list):
    ws = [w for w in warped_list if w is not None]
    x0 = min(w.x0 for w in ws)
    y0 = min(w.y0 for w in ws)
    x1 = max(w.x0 + w.mask.shape[1] for w in ws)
    y1 = max(w.y0 + w.mask.shape[0] for w in ws)
    return x0, y0, x1, y1


def place(warped, region):
    """Warped patch -> (data, mask) arrays covering `region` = (x0, y0, x1, y1) (exclusive end)."""
    x0, y0, x1, y1 = region
    C = warped.data.shape[2]
    data = np.zeros((y1 - y0, x1 - x0, C), np.float32)
    mask = np.zeros((y1 - y0, x1 - x0), bool)
    h, w = warped.mask.shape
    sy, sx = warped.y0 - y0, warped.x0 - x0
    data[sy:sy + h, sx:sx + w] = warped.data
    mask[sy:sy + h, sx:sx + w] = warped.mask
    return data, mask


def blend_pair(w1, w2, c1, c2, band):
    """Blend two Warped patches. c1, c2 are canvas coordinates.

    Returns dict with region, I1, I2, M1, M2, overlap, alpha, dmid (t - t_mid) and blended image."""
    region = _region([w1, w2])
    I1, M1 = place(w1, region)
    I2, M2 = place(w2, region)
    ov = M1 & M2
    off = np.array([region[0], region[1]], np.float64)
    alpha, dmid = band_alpha(ov, np.asarray(c1) - off, np.asarray(c2) - off, band)
    out = np.zeros_like(I1)
    only1, only2 = M1 & ~M2, M2 & ~M1
    out[only1] = I1[only1]
    out[only2] = I2[only2]
    a = alpha[ov][:, None]
    out[ov] = a * I1[ov] + (1 - a) * I2[ov]
    return {"region": region, "I1": I1, "I2": I2, "M1": M1, "M2": M2, "overlap": ov,
            "alpha": alpha, "dmid": dmid, "blended": out, "mask": M1 | M2}


def composite(warped_list, centres, canvas_w, canvas_h, band, channels=3):
    """Sequential compositing on the full canvas in list order. Returns (image, mask)."""
    canvas = np.zeros((canvas_h, canvas_w, channels), np.float32)
    cmask = np.zeros((canvas_h, canvas_w), bool)
    prev_c = None
    for wp, c in zip(warped_list, centres):
        if wp is None:
            continue
        h, w = wp.mask.shape
        sl = (slice(wp.y0, wp.y0 + h), slice(wp.x0, wp.x0 + w))
        creg, mreg = canvas[sl], cmask[sl]
        new = wp.mask
        ov = mreg & new
        only_new = new & ~mreg
        creg[only_new] = wp.data[only_new]
        if ov.any() and prev_c is not None:
            off = np.array([wp.x0, wp.y0], np.float64)
            alpha, _ = band_alpha(ov, np.asarray(prev_c) - off, np.asarray(c) - off, band)
            a = alpha[ov][:, None]
            creg[ov] = a * creg[ov] + (1 - a) * wp.data[ov]
        elif ov.any():
            creg[ov] = wp.data[ov]
        mreg |= new
        prev_c = c
    return canvas, cmask


def luminance(img):
    img = np.asarray(img, np.float32)
    if img.ndim == 2:
        return img
    if img.shape[2] == 1:
        return img[..., 0]
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]   # RGB order


def blend_metrics(pair, strip_halfwidth=1.5, ghost_threshold=0.05):
    """Seam visibility and ghosting measures for a blend_pair result (definitions in ASSUMPTIONS.md).

    seam_excess_grad : mean |grad B| on the seam strip (|t - t_mid| <= strip_halfwidth) minus the
                       mean of (|grad I1| + |grad I2|)/2 there; > 0 means the blend added an edge
    seam_grad_ratio  : the same as a ratio
    ghost_mean       : mean over the overlap of 4 alpha (1 - alpha) |I1 - I2| (luminance);
                       large when misaligned content is mixed (double images)
    ghost_area_px    : overlap pixels where that quantity exceeds ghost_threshold
    misalign_mean    : mean |I1 - I2| over the overlap (independent of the band)
    exposure_diff    : mean(I1) - mean(I2) over the overlap
    """
    ov = pair["overlap"]
    n_ov = int(ov.sum())
    res = {"overlap_px": n_ov}
    if n_ov == 0:
        res.update(seam_excess_grad=None, seam_grad_ratio=None, ghost_mean=None, ghost_area_px=None,
                   misalign_mean=None, exposure_diff=None, strip_px=0)
        return res
    B, I1, I2 = luminance(pair["blended"]), luminance(pair["I1"]), luminance(pair["I2"])
    gb = np.hypot(*gradients(B))
    g1 = np.hypot(*gradients(I1))
    g2 = np.hypot(*gradients(I2))
    strip = ov & (np.abs(np.nan_to_num(pair["dmid"], nan=1e9)) <= strip_halfwidth)
    # keep the strip away from the overlap border, where the source gradients are not defined
    inner = ov.copy()
    inner[1:] &= ov[:-1]
    inner[:-1] &= ov[1:]
    inner[:, 1:] &= ov[:, :-1]
    inner[:, :-1] &= ov[:, 1:]
    strip &= inner
    a = pair["alpha"]
    diff = np.abs(I1 - I2)
    ghost = 4.0 * a * (1.0 - a) * diff
    if strip.any():
        ref = 0.5 * (g1[strip] + g2[strip])
        res["seam_excess_grad"] = float(gb[strip].mean() - ref.mean())
        res["seam_grad_ratio"] = float(gb[strip].mean() / max(ref.mean(), 1e-12))
    else:
        res["seam_excess_grad"] = None
        res["seam_grad_ratio"] = None
    res.update(strip_px=int(strip.sum()), ghost_mean=float(ghost[ov].mean()),
               ghost_area_px=int((ghost[ov] > ghost_threshold).sum()),
               misalign_mean=float(diff[ov].mean()),
               exposure_diff=float(I1[ov].mean() - I2[ov].mean()))
    return res
