"""Warping frames into the reference canvas, NumPy only.

Canvas: a frame point p maps to canvas pixel T @ H_{j->ref} @ p, where T translates the bounding
box of all projected frames to start at (0, 0). Every warp returns a `Warped` patch that only
covers the frame's bounding box on the canvas (memory stays proportional to the frame).

Inverse warping: each canvas pixel q is sent back with (T H)^-1; it is valid when it lands inside
the source image [0, W-1] x [0, H-1] (with w > 0), and is sampled with nearest or bilinear
interpolation.

Forward warping: each source pixel is sent forward with T H and written ("splatted") to the
nearest canvas pixel, or spread over the 4 surrounding pixels with bilinear weights; values are
normalised by the accumulated weight.

Footprint and holes (E5): the footprint of a frame is the set of canvas pixels whose inverse image
lies inside the source image - exactly the pixels inverse warping fills. A hole is a footprint
pixel that received no contribution (coverage mask, never the pixel colour, so genuinely black
image content is never counted as a hole). Holes are counted inside the footprint eroded by
`hole_margin` px, so the 1-pixel ragged edge of the quadrilateral is not counted.
"""
from dataclasses import dataclass
import numpy as np

from .homography import orient_H, normalize_H
from .imgproc import bilinear_sample, nearest_sample, min_filter_bool


@dataclass
class Warped:
    data: np.ndarray       # (h, w, C) float32 values inside the patch
    mask: np.ndarray       # (h, w) bool, pixel has a value
    x0: int                # patch origin on the canvas
    y0: int
    footprint: np.ndarray = None   # (h, w) bool, inverse image inside the source (forward warps)

    @property
    def shape(self):
        return self.mask.shape


# --------------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------------
def frame_corners(w, h, edges=False):
    """Corners in order TL, TR, BR, BL; pixel centres (0..w-1) or outer pixel edges (-0.5..w-0.5)."""
    if edges:
        return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)


def frame_boundary(w, h, n_per_edge=64):
    c = frame_corners(w, h)
    pts = []
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        t = np.linspace(0, 1, n_per_edge, endpoint=False)[:, None]
        pts.append(a + t * (b - a))
    return np.concatenate(pts)


def map_points(H, pts):
    """Project with a sign-oriented H; returns (xy, w) with NaN for w <= 0."""
    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, np.float64).T
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = q[:, :2] / w[:, None]
    xy[w <= 1e-12] = np.nan
    return xy, w


def polygon_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def area_stretch(H, w, h):
    """Area of the frame's projected quadrilateral / original frame area (outer pixel edges).

    inf when a corner falls behind the reference plane (the projected region is unbounded)."""
    Ho = orient_H(H, ((w - 1) / 2.0, (h - 1) / 2.0))
    xy, ww = map_points(Ho, frame_corners(w, h, edges=True))
    if np.any(ww <= 1e-12) or not np.all(np.isfinite(xy)):
        return float("inf")
    return polygon_area(xy) / float(w * h)


def compute_canvas(Hs, sizes, max_side=12000, ref=None):
    """Bounding box of all projected frames.

    Hs: list of H_{j->ref} (None entries are skipped); sizes: list of (w, h).
    If a frame reaches behind the reference plane (unbounded) or the box exceeds max_side, the box
    is clipped to max_side around the reference frame and `clipped` is set."""
    xs, ys, unbounded = [], [], False
    oriented = []
    for H, (w, h) in zip(Hs, sizes):
        if H is None:
            oriented.append(None)
            continue
        Ho = orient_H(normalize_H(H), ((w - 1) / 2.0, (h - 1) / 2.0))
        oriented.append(Ho)
        xy, ww = map_points(Ho, frame_boundary(w, h))
        if np.any(ww <= 1e-12):
            unbounded = True
        ok = np.all(np.isfinite(xy), axis=1)
        xs.append(xy[ok, 0])
        ys.append(xy[ok, 1])
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    xmin, xmax = float(np.floor(xs.min())), float(np.ceil(xs.max()))
    ymin, ymax = float(np.floor(ys.min())), float(np.ceil(ys.max()))
    full = {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
            "width": (xmax - xmin + 1) if not unbounded else float("inf"),
            "height": (ymax - ymin + 1) if not unbounded else float("inf")}
    clipped = unbounded or (xmax - xmin + 1) > max_side or (ymax - ymin + 1) > max_side
    if clipped:
        if ref is not None and Hs[ref] is not None:
            w, h = sizes[ref]
            cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        else:
            cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        half = (max_side - 1) // 2
        xmin, xmax = max(xmin, np.floor(cx) - half), min(xmax, np.floor(cx) + half)
        ymin, ymax = max(ymin, np.floor(cy) - half), min(ymax, np.floor(cy) + half)
    T = np.array([[1.0, 0.0, -xmin], [0.0, 1.0, -ymin], [0.0, 0.0, 1.0]])
    W, Hh = int(xmax - xmin + 1), int(ymax - ymin + 1)
    to_canvas = [None if Ho is None else T @ Ho for Ho in oriented]
    return {"T": T, "width": W, "height": Hh, "clipped": bool(clipped), "unbounded": bool(unbounded),
            "full_bounds": full, "to_canvas": to_canvas}


def _patch_bbox(H_to_canvas, w, h, canvas_w, canvas_h, pad=2):
    xy, ww = map_points(H_to_canvas, frame_boundary(w, h, 128))
    ok = np.all(np.isfinite(xy), axis=1)
    if np.any(ww <= 1e-12):
        # part of the frame is behind the plane: its visible image can reach the canvas border
        return 0, 0, canvas_w - 1, canvas_h - 1
    if not ok.any():
        return None
    x0 = int(max(0, np.floor(xy[ok, 0].min()) - pad))
    y0 = int(max(0, np.floor(xy[ok, 1].min()) - pad))
    x1 = int(min(canvas_w - 1, np.ceil(xy[ok, 0].max()) + pad))
    y1 = int(min(canvas_h - 1, np.ceil(xy[ok, 1].max()) + pad))
    if x1 < x0 or y1 < y0:
        return None
    return x0, y0, x1, y1


def _as3(img):
    img = np.asarray(img, np.float32)
    return img[..., None] if img.ndim == 2 else img


def _inverse_map(Hinv, x0, y0, x1, y1, rows):
    """Source coordinates of canvas pixels in rows [rows) of the patch."""
    xs = np.arange(x0, x1 + 1, dtype=np.float64)
    ys = np.arange(rows[0], rows[1], dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    q0 = Hinv[0, 0] * X + Hinv[0, 1] * Y + Hinv[0, 2]
    q1 = Hinv[1, 0] * X + Hinv[1, 1] * Y + Hinv[1, 2]
    q2 = Hinv[2, 0] * X + Hinv[2, 1] * Y + Hinv[2, 2]
    pos = q2 > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = np.where(pos, q0 / np.where(pos, q2, 1.0), -1e9)
        sy = np.where(pos, q1 / np.where(pos, q2, 1.0), -1e9)
    return sx, sy


def footprint_mask(H_to_canvas, w, h, bbox, chunk_rows=512):
    """Canvas pixels of `bbox` whose inverse image lies inside the w x h source."""
    x0, y0, x1, y1 = bbox
    Hinv = np.linalg.inv(orient_H(H_to_canvas, ((w - 1) / 2.0, (h - 1) / 2.0)))
    out = np.zeros((y1 - y0 + 1, x1 - x0 + 1), bool)
    for r0 in range(y0, y1 + 1, chunk_rows):
        r1 = min(y1 + 1, r0 + chunk_rows)
        sx, sy = _inverse_map(Hinv, x0, y0, x1, y1, (r0, r1))
        out[r0 - y0:r1 - y0] = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    return out


def inverse_warp(img, H_to_canvas, canvas_w, canvas_h, interp="bilinear", chunk_rows=256):
    """Inverse warping of `img` with H_to_canvas (frame -> canvas pixel). Returns Warped or None."""
    img3 = _as3(img)
    h, w = img3.shape[:2]
    bbox = _patch_bbox(H_to_canvas, w, h, canvas_w, canvas_h)
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    # orient first: then a canvas pixel in front of the plane maps back with w > 0
    Hinv = np.linalg.inv(orient_H(H_to_canvas, ((w - 1) / 2.0, (h - 1) / 2.0)))
    ph, pw = y1 - y0 + 1, x1 - x0 + 1
    data = np.zeros((ph, pw, img3.shape[2]), np.float32)
    mask = np.zeros((ph, pw), bool)
    sampler = bilinear_sample if interp == "bilinear" else nearest_sample
    for r0 in range(y0, y1 + 1, chunk_rows):
        r1 = min(y1 + 1, r0 + chunk_rows)
        sx, sy = _inverse_map(Hinv, x0, y0, x1, y1, (r0, r1))
        inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        if not inside.any():
            continue
        vals, _ = sampler(img3, sx[inside], sy[inside])
        sub = data[r0 - y0:r1 - y0]
        sub[inside] = vals
        mask[r0 - y0:r1 - y0] = inside
    return Warped(data, mask, x0, y0, footprint=mask.copy())


def forward_warp(img, H_to_canvas, canvas_w, canvas_h, interp="nearest", chunk_rows=256):
    """Forward warping (splatting). Returns Warped with `footprint` for hole counting, or None."""
    img3 = _as3(img)
    h, w, C = img3.shape
    bbox = _patch_bbox(H_to_canvas, w, h, canvas_w, canvas_h)
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    ph, pw = y1 - y0 + 1, x1 - x0 + 1
    Hc = orient_H(H_to_canvas, ((w - 1) / 2.0, (h - 1) / 2.0))
    acc = np.zeros((ph * pw, C), np.float32)
    wsum = np.zeros(ph * pw, np.float32)
    xs = np.arange(w, dtype=np.float64)
    for r0 in range(0, h, chunk_rows):
        r1 = min(h, r0 + chunk_rows)
        X, Y = np.meshgrid(xs, np.arange(r0, r1, dtype=np.float64))
        q0 = Hc[0, 0] * X + Hc[0, 1] * Y + Hc[0, 2]
        q1 = Hc[1, 0] * X + Hc[1, 1] * Y + Hc[1, 2]
        q2 = Hc[2, 0] * X + Hc[2, 1] * Y + Hc[2, 2]
        pos = q2 > 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            dx = q0 / np.where(pos, q2, 1.0) - x0
            dy = q1 / np.where(pos, q2, 1.0) - y0
        vals = img3[r0:r1].reshape(-1, C).astype(np.float64)
        dx, dy, pos = dx.ravel(), dy.ravel(), pos.ravel()
        if interp == "nearest":
            ix = np.floor(dx + 0.5)
            iy = np.floor(dy + 0.5)
            ok = pos & (ix >= 0) & (ix < pw) & (iy >= 0) & (iy < ph)
            flat = (iy[ok] * pw + ix[ok]).astype(np.int64)
            wsum += np.bincount(flat, minlength=ph * pw)
            for ch in range(C):
                acc[:, ch] += np.bincount(flat, weights=vals[ok, ch], minlength=ph * pw)
        else:
            fx0, fy0 = np.floor(dx), np.floor(dy)
            fx, fy = dx - fx0, dy - fy0
            for ox in (0, 1):
                for oy in (0, 1):
                    ix, iy = fx0 + ox, fy0 + oy
                    wgt = (fx if ox else 1 - fx) * (fy if oy else 1 - fy)
                    ok = pos & (ix >= 0) & (ix < pw) & (iy >= 0) & (iy < ph) & (wgt > 0)
                    flat = (iy[ok] * pw + ix[ok]).astype(np.int64)
                    wsum += np.bincount(flat, weights=wgt[ok], minlength=ph * pw)
                    for ch in range(C):
                        acc[:, ch] += np.bincount(flat, weights=wgt[ok] * vals[ok, ch], minlength=ph * pw)
    covered = wsum > 1e-9
    data = np.zeros((ph * pw, C), np.float32)
    data[covered] = (acc[covered] / wsum[covered, None]).astype(np.float32)
    fp = footprint_mask(H_to_canvas, w, h, bbox)
    return Warped(data.reshape(ph, pw, C), covered.reshape(ph, pw), x0, y0, footprint=fp)


def warp(img, H_to_canvas, canvas_w, canvas_h, method="inverse", interp="bilinear"):
    if method == "inverse":
        return inverse_warp(img, H_to_canvas, canvas_w, canvas_h, interp)
    if method == "forward":
        return forward_warp(img, H_to_canvas, canvas_w, canvas_h, interp)
    raise ValueError(f"unknown warping method {method!r}")


def count_holes(warped, hole_margin=1):
    """Holes = footprint (eroded by hole_margin px) minus covered pixels. Returns (count, hole mask)."""
    fp = warped.footprint if warped.footprint is not None else warped.mask
    core = min_filter_bool(fp, 2 * hole_margin + 1) if hole_margin > 0 else fp
    holes = core & ~warped.mask
    return int(holes.sum()), holes


def paste(canvas, cmask, warped):
    """Copy a Warped patch onto a full canvas (no blending; later frames overwrite)."""
    h, w = warped.mask.shape
    sl = (slice(warped.y0, warped.y0 + h), slice(warped.x0, warped.x0 + w))
    canvas[sl][warped.mask] = warped.data[warped.mask]
    cmask[sl] |= warped.mask
