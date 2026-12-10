"""Key-point detection: Harris (fixed scale) and the SIFT detector, both in NumPy.

Coordinates are in the pixel grid of the input image (pixel centres at integers). For SIFT, octave
o is obtained by keeping every 2**o-th pixel, so octave pixel k is input pixel k * 2**o; when the
image is doubled first (E1b improvement "upsample") octave -1 has input pixel x at 2x.

Baseline SIFT detector (assignment Section 2.2 and lecture 6, slides 72-78): Gaussian scale space in
which sigma grows by k = sqrt(2) per level (lecture example "k = sqrt(2), n = 4": 5 Gaussian and 4
DoG images per octave), octaves made by downsampling by 2 (>= 2 octaves), differences of Gaussians,
extrema over the 26 neighbours in a 3x3x3 block, |D| above a contrast threshold (assignment).
Harris (lecture 6, slides 53-58): Sobel derivatives, second-moment matrix M with Gaussian weights w,
R = det(M) - alpha trace(M)^2 (alpha 0.04-0.06), threshold on R, non-maximum suppression.
Optional E1b improvements (all off in the baseline, see src/sift_variants.py for the citations):
  s3_sampling - 3 intervals per octave, k = 2**(1/3) (Lowe 2004, Sec. 3.2) instead of the lecture's sqrt(2)
  upsample  - double the input image before building the scale space (Lowe 2004, Sec. 3.3)
  subpixel  - quadratic (Taylor) fit of the location and scale (Lowe 2004, Sec. 4; Brown & Lowe 2002)
  edge      - reject edge responses with the Hessian ratio test, r = 10 (Lowe 2004, Sec. 4.1)
"""
from dataclasses import dataclass, field
import numpy as np

from .imgproc import gaussian_blur, gradients, max_filter, upsample2x, sobel


# --------------------------------------------------------------------------------------------
# key-point container
# --------------------------------------------------------------------------------------------
@dataclass
class Keypoints:
    x: np.ndarray            # input-image coordinates
    y: np.ndarray
    sigma: np.ndarray        # scale in input-image pixels
    octave: np.ndarray       # int octave index (-1 if upsampled)
    level: np.ndarray        # int Gaussian level used for description
    level_f: np.ndarray      # float level (sub-scale position) inside the octave
    xo: np.ndarray           # coordinates in the octave image
    yo: np.ndarray
    response: np.ndarray     # DoG value (SIFT) or Harris response
    angle: np.ndarray = field(default=None)   # radians, filled by the descriptor stage
    detector: str = "sift"

    def __len__(self):
        return len(self.x)

    @property
    def xy(self):
        return np.stack([self.x, self.y], axis=1).astype(np.float64)

    def subset(self, idx):
        idx = np.asarray(idx)
        kw = {k: (getattr(self, k)[idx] if isinstance(getattr(self, k), np.ndarray) else getattr(self, k))
              for k in ("x", "y", "sigma", "octave", "level", "level_f", "xo", "yo", "response", "angle")}
        return Keypoints(detector=self.detector, **kw)

    @staticmethod
    def concat(parts, detector):
        parts = [p for p in parts if len(p)]
        if not parts:
            return Keypoints.empty(detector)
        kw = {}
        for k in ("x", "y", "sigma", "octave", "level", "level_f", "xo", "yo", "response"):
            kw[k] = np.concatenate([getattr(p, k) for p in parts])
        if all(p.angle is not None for p in parts):
            kw["angle"] = np.concatenate([p.angle for p in parts])
        return Keypoints(detector=detector, **kw)

    @staticmethod
    def empty(detector="sift"):
        z = np.zeros(0)
        zi = np.zeros(0, np.int64)
        return Keypoints(z, z, z, zi, zi, z, z, z, z, None, detector)


# --------------------------------------------------------------------------------------------
# scale space (also used by the descriptor)
# --------------------------------------------------------------------------------------------
class ScaleSpace:
    """Gaussian images per octave plus the scale bookkeeping.

    gaussians[i] is an array (n_levels, H_o, W_o) for octave index octaves[i].
    sigma of level l inside an octave = sigma0 * 2**(l / n_intervals) (in octave pixels).
    """

    def __init__(self, gaussians, octaves, sigma0, n_intervals, dogs=None):
        self.gaussians = gaussians
        self.octaves = list(octaves)
        self.sigma0 = sigma0
        self.n_intervals = n_intervals
        self.dogs = dogs
        self._grad_cache = {}

    def octave_index(self, octave):
        return self.octaves.index(int(octave))

    def level_sigma(self, level_f):
        return self.sigma0 * 2.0 ** (np.asarray(level_f, np.float64) / self.n_intervals)

    def image(self, octave, level):
        return self.gaussians[self.octave_index(octave)][int(level)]

    def grad(self, octave, level):
        key = (int(octave), int(level))
        if key not in self._grad_cache:
            gx, gy = gradients(self.image(octave, level))
            self._grad_cache[key] = (gx, gy)
        return self._grad_cache[key]

    def release(self):
        """Drop arrays that are no longer needed (keeps memory low on large frames)."""
        self.dogs = None
        self._grad_cache = {}


def octave_factor(octave):
    return 2.0 ** int(octave)


def build_scale_space(gray, n_octaves=None, n_intervals=2, sigma0=1.6, init_sigma=0.5,
                      upsample=False, min_octave_size=16, keep_dogs=True):
    """Gaussian scale space and differences of Gaussians (Lowe 2004, Sec. 3).

    The input is assumed to carry a blur of `init_sigma` already (camera/antialiasing).
    Each octave has n_intervals + 3 Gaussian images and n_intervals + 2 DoG images, so extrema can
    be searched on n_intervals levels.
    """
    img = np.asarray(gray, np.float32)
    first = 0
    if upsample:
        img = upsample2x(img)
        init_sigma = 2.0 * init_sigma
        first = -1
    base = gaussian_blur(img, np.sqrt(max(sigma0 ** 2 - init_sigma ** 2, 1e-4)))
    if n_octaves is None:
        n_octaves = int(np.floor(np.log2(min(base.shape) / float(min_octave_size)))) + 1
    n_octaves = max(2, int(n_octaves))           # assignment: at least two octaves
    s = n_intervals
    sig = [sigma0 * 2.0 ** (i / s) for i in range(s + 3)]
    incr = [0.0] + [np.sqrt(sig[i] ** 2 - sig[i - 1] ** 2) for i in range(1, s + 3)]

    gaussians, dogs, octaves = [], [], []
    g0 = base
    for oi in range(n_octaves):
        if oi > 0:
            g0 = gaussians[-1][s][::2, ::2]        # sigma = 2*sigma0 -> next octave base
            if min(g0.shape) < 4:
                break
        levels = np.empty((s + 3,) + g0.shape, np.float32)
        levels[0] = g0
        for i in range(1, s + 3):
            levels[i] = gaussian_blur(levels[i - 1], incr[i])
        gaussians.append(levels)
        if keep_dogs:
            dogs.append(levels[1:] - levels[:-1])
        octaves.append(first + oi)
    return ScaleSpace(gaussians, octaves, sigma0, s, dogs if keep_dogs else None)


# --------------------------------------------------------------------------------------------
# SIFT detector
# --------------------------------------------------------------------------------------------
def find_dog_extrema(dog, threshold, border):
    """Strict extrema over the 26 neighbours with |D| > threshold.

    dog: (L, H, W). Returns arrays (level, y, x) with level in 1..L-2.
    """
    L, H, W = dog.shape
    c = dog[1:-1, 1:-1, 1:-1]
    is_max = c > threshold
    is_min = c < -threshold
    for dl in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dl == 0 and dy == 0 and dx == 0:
                    continue
                nb = dog[1 + dl:L - 1 + dl, 1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
                is_max &= c > nb
                is_min &= c < nb
    lv, yy, xx = np.nonzero(is_max | is_min)
    lv, yy, xx = lv + 1, yy + 1, xx + 1
    keep = (yy >= border) & (yy < H - border) & (xx >= border) & (xx < W - border)
    return lv[keep], yy[keep], xx[keep]


def _dog_derivatives(D, l, y, x):
    """Gradient (3,) and Hessian (3,3) of the DoG at integer positions, finite differences.

    Order of the variables: (x, y, s)."""
    v = D[l, y, x]
    dx = 0.5 * (D[l, y, x + 1] - D[l, y, x - 1])
    dy = 0.5 * (D[l, y + 1, x] - D[l, y - 1, x])
    ds = 0.5 * (D[l + 1, y, x] - D[l - 1, y, x])
    dxx = D[l, y, x + 1] + D[l, y, x - 1] - 2 * v
    dyy = D[l, y + 1, x] + D[l, y - 1, x] - 2 * v
    dss = D[l + 1, y, x] + D[l - 1, y, x] - 2 * v
    dxy = 0.25 * (D[l, y + 1, x + 1] - D[l, y + 1, x - 1] - D[l, y - 1, x + 1] + D[l, y - 1, x - 1])
    dxs = 0.25 * (D[l + 1, y, x + 1] - D[l + 1, y, x - 1] - D[l - 1, y, x + 1] + D[l - 1, y, x - 1])
    dys = 0.25 * (D[l + 1, y + 1, x] - D[l + 1, y - 1, x] - D[l - 1, y + 1, x] + D[l - 1, y - 1, x])
    g = np.stack([dx, dy, ds], axis=1)
    Hm = np.empty((len(v), 3, 3), np.float64)
    Hm[:, 0, 0], Hm[:, 1, 1], Hm[:, 2, 2] = dxx, dyy, dss
    Hm[:, 0, 1] = Hm[:, 1, 0] = dxy
    Hm[:, 0, 2] = Hm[:, 2, 0] = dxs
    Hm[:, 1, 2] = Hm[:, 2, 1] = dys
    return v.astype(np.float64), g.astype(np.float64), Hm


def refine_extrema(D, lv, yy, xx, threshold, border, max_iter=5):
    """Sub-pixel/sub-scale localisation by a quadratic fit (Lowe 2004, Sec. 4).

    Returns (keep mask, x_f, y_f, l_f, value) for the input candidates. A candidate moves to the
    neighbouring sample when an offset exceeds 0.5 and is dropped when it does not converge, leaves
    the valid range, or its interpolated |D| falls below `threshold`."""
    L, H, W = D.shape
    n = len(lv)
    l = lv.astype(np.int64).copy()
    y = yy.astype(np.int64).copy()
    x = xx.astype(np.int64).copy()
    off = np.zeros((n, 3))
    val = np.zeros(n)
    active = np.ones(n, bool)
    done = np.zeros(n, bool)
    for _ in range(max_iter):
        idx = np.nonzero(active & ~done)[0]
        if len(idx) == 0:
            break
        v, g, Hm = _dog_derivatives(D, l[idx], y[idx], x[idx])
        det = np.linalg.det(Hm)
        ok = np.abs(det) > 1e-12
        o = np.zeros((len(idx), 3))
        if ok.any():
            o[ok] = -np.linalg.solve(Hm[ok], g[ok][..., None])[..., 0]
        bad = ~ok | ~np.all(np.isfinite(o), axis=1)
        active[idx[bad]] = False
        conv = ~bad & np.all(np.abs(o) <= 0.5, axis=1)
        ci = idx[conv]
        off[ci] = o[conv]
        val[ci] = v[conv] + 0.5 * np.sum(g[conv] * o[conv], axis=1)
        done[ci] = True
        mi = ~bad & ~conv
        mv = idx[mi]
        x[mv] += np.round(o[mi, 0]).astype(np.int64)
        y[mv] += np.round(o[mi, 1]).astype(np.int64)
        l[mv] += np.round(o[mi, 2]).astype(np.int64)
        out = (l[mv] < 1) | (l[mv] > L - 2) | (y[mv] < border) | (y[mv] >= H - border) | \
              (x[mv] < border) | (x[mv] >= W - border)
        active[mv[out]] = False
    keep = done & active & (np.abs(val) > threshold)
    return keep, x + off[:, 0], y + off[:, 1], l + off[:, 2], val, (l, y, x)


def edge_response_ok(D, lv, yy, xx, r=10.0):
    """Hessian ratio test tr^2/det < (r+1)^2/r on the 2x2 spatial Hessian (Lowe 2004, Sec. 4.1)."""
    v = D[lv, yy, xx]
    dxx = D[lv, yy, xx + 1] + D[lv, yy, xx - 1] - 2 * v
    dyy = D[lv, yy + 1, xx] + D[lv, yy - 1, xx] - 2 * v
    dxy = 0.25 * (D[lv, yy + 1, xx + 1] - D[lv, yy + 1, xx - 1] - D[lv, yy - 1, xx + 1] + D[lv, yy - 1, xx - 1])
    tr = dxx + dyy
    det = dxx * dyy - dxy ** 2
    return (det > 0) & (tr ** 2 * r < (r + 1) ** 2 * det)


DEFAULT_SIFT = {
    "n_octaves": None,          # None: as many as fit (>= 2)
    "n_intervals": 2,           # k = 2**(1/2) = sqrt(2) as in the lecture (Lowe 2004 uses 3)
    "sigma0": 1.6,
    "init_sigma": 0.5,
    "contrast_threshold": 0.015,
    "border": 5,
    "edge_r": 10.0,
    "max_keypoints": None,      # optional cap, strongest |D| first
    "improvements": [],         # E1b, see src/sift_variants.py
}


def sift_detect(gray, cfg=None):
    """SIFT key-points of a grey float image in [0, 1]. Returns (Keypoints, ScaleSpace)."""
    c = dict(DEFAULT_SIFT)
    c.update(cfg or {})
    imp = set(c.get("improvements") or [])
    if "s3_sampling" in imp:                     # E1b: Lowe's 3 intervals per octave (Sec. 3.2)
        c["n_intervals"] = 3
    ss = build_scale_space(gray, c["n_octaves"], c["n_intervals"], c["sigma0"], c["init_sigma"],
                           upsample="upsample" in imp)
    parts = []
    for oi, octv in enumerate(ss.octaves):
        D = ss.dogs[oi]
        lv, yy, xx = find_dog_extrema(D, c["contrast_threshold"] * (0.5 if "subpixel" in imp else 1.0),
                                      c["border"])
        if len(lv) == 0:
            continue
        if "subpixel" in imp:
            keep, xf, yf, lf, val, (li, yi, xi) = refine_extrema(D, lv, yy, xx, c["contrast_threshold"], c["border"])
            lv, yy, xx = li[keep], yi[keep], xi[keep]
            xf, yf, lf, val = xf[keep], yf[keep], lf[keep], val[keep]
        else:
            xf, yf, lf = xx.astype(np.float64), yy.astype(np.float64), lv.astype(np.float64)
            val = D[lv, yy, xx].astype(np.float64)
        if "edge" in imp and len(lv):
            ok = edge_response_ok(D, lv, yy, xx, c["edge_r"])
            lv, yy, xx, xf, yf, lf, val = lv[ok], yy[ok], xx[ok], xf[ok], yf[ok], lf[ok], val[ok]
        if len(lv) == 0:
            continue
        f = octave_factor(octv)
        level_int = np.clip(np.round(lf), 1, c["n_intervals"]).astype(np.int64)
        parts.append(Keypoints(
            x=xf * f, y=yf * f, sigma=ss.level_sigma(lf) * f,
            octave=np.full(len(lv), octv, np.int64), level=level_int, level_f=lf,
            xo=xf, yo=yf, response=val, detector="sift"))
    kps = Keypoints.concat(parts, "sift")
    if c.get("max_keypoints") and len(kps) > c["max_keypoints"]:
        order = np.argsort(-np.abs(kps.response), kind="stable")[:c["max_keypoints"]]
        kps = kps.subset(np.sort(order))
    ss.dogs = None                                  # not needed after detection
    return kps, ss


# --------------------------------------------------------------------------------------------
# Harris detector (fixed scale)
# --------------------------------------------------------------------------------------------
DEFAULT_HARRIS = {
    "sigma_i": 2.0,             # Gaussian weights w of the second-moment matrix (window scale)
    "k": 0.04,
    "rel_threshold": 0.01,      # R > rel_threshold * max(R)
    "nms_radius": 3,            # (2r+1)^2 non-maximum suppression window
    "border": 8,
    "max_keypoints": None,
    "descriptor_sigma": 1.6,    # fixed scale handed to the SIFT descriptor
}


def harris_response(gray, sigma_i=2.0, k=0.04):
    """R = det(M) - k trace(M)^2, M = sum_w [Ix^2, IxIy; IxIy, Iy^2] with Sobel Ix, Iy and Gaussian w."""
    ix, iy = sobel(np.asarray(gray, np.float32))
    sxx = gaussian_blur(ix * ix, sigma_i)
    syy = gaussian_blur(iy * iy, sigma_i)
    sxy = gaussian_blur(ix * iy, sigma_i)
    return sxx * syy - sxy * sxy - k * (sxx + syy) ** 2


def harris_detect(gray, cfg=None):
    """Harris corners at a fixed scale. Returns (Keypoints, ScaleSpace) where the scale space holds
    the single Gaussian image (sigma = descriptor_sigma) used to describe them."""
    c = dict(DEFAULT_HARRIS)
    c.update(cfg or {})
    gray = np.asarray(gray, np.float32)
    R = harris_response(gray, c["sigma_i"], c["k"])
    rmax = float(R.max()) if R.size else 0.0
    H, W = R.shape
    if rmax <= 0:
        kps = Keypoints.empty("harris")
    else:
        local_max = R >= max_filter(R, 2 * c["nms_radius"] + 1)
        mask = local_max & (R > c["rel_threshold"] * rmax)
        b = c["border"]
        mask[:b] = False
        mask[H - b:] = False
        mask[:, :b] = False
        mask[:, W - b:] = False
        ys, xs = np.nonzero(mask)
        resp = R[ys, xs]
        order = np.argsort(-resp, kind="stable")
        if c.get("max_keypoints"):
            order = order[:c["max_keypoints"]]
        ys, xs, resp = ys[order], xs[order], resp[order]
        n = len(xs)
        kps = Keypoints(x=xs.astype(np.float64), y=ys.astype(np.float64),
                        sigma=np.full(n, c["descriptor_sigma"]), octave=np.zeros(n, np.int64),
                        level=np.zeros(n, np.int64), level_f=np.zeros(n), xo=xs.astype(np.float64),
                        yo=ys.astype(np.float64), response=resp.astype(np.float64), detector="harris")
    # single-scale "scale space": the image blurred to descriptor_sigma (assumed camera blur 0.5)
    sig = c["descriptor_sigma"]
    g = gaussian_blur(gray, np.sqrt(max(sig ** 2 - 0.25, 1e-4)))
    ss = ScaleSpace([g[None]], [0], sig, 1)
    return kps, ss
