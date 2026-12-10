"""Low-level image operations written with NumPy only.

Conventions used throughout the project
  * images are float32 arrays; grey images are (H, W) with values in [0, 1]
  * pixel centres sit at integer coordinates: pixel (row r, column c) is the point x = c, y = r
    (the same convention as test_pairs.py), so the valid sampling area of a W x H image is
    0 <= x <= W - 1, 0 <= y <= H - 1
"""
import numpy as np


def gaussian_kernel1d(sigma, truncate=3.0):
    """Normalised 1-D Gaussian taps, radius ceil(truncate * sigma)."""
    if sigma <= 1e-6:
        return np.ones(1, np.float32)
    r = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def correlate1d(img, kernel, axis, mode="reflect"):
    """Correlate `img` with a 1-D kernel along `axis` (shift-and-add, one pass per tap).

    `mode` is a numpy.pad mode; "reflect" mirrors without repeating the edge pixel (OpenCV's
    BORDER_REFLECT_101). For a symmetric kernel correlation equals convolution.
    """
    kernel = np.asarray(kernel, np.float32)
    r = len(kernel) // 2
    if r == 0:
        return img.astype(np.float32) * kernel[0]
    pad = [(0, 0)] * img.ndim
    n = img.shape[axis]
    pad[axis] = (r, r)
    # numpy's reflect padding needs the axis to be longer than the pad width
    p = np.pad(img.astype(np.float32, copy=False), pad, mode=mode if n > r else "edge")
    out = np.zeros(img.shape, np.float32)
    sl = [slice(None)] * img.ndim
    for i, w in enumerate(kernel):
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def gaussian_blur(img, sigma, truncate=3.0):
    """Separable Gaussian blur of a (H, W) or (H, W, C) image."""
    if sigma <= 1e-6:
        return img.astype(np.float32, copy=True)
    k = gaussian_kernel1d(sigma, truncate)
    return correlate1d(correlate1d(img, k, 0), k, 1)


def gradients(img):
    """Central differences (I[x+1] - I[x-1]) / 2, one-sided at the borders. Returns (gx, gy)."""
    img = img.astype(np.float32, copy=False)
    gx = np.empty_like(img)
    gy = np.empty_like(img)
    gx[:, 1:-1] = 0.5 * (img[:, 2:] - img[:, :-2])
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[1:-1] = 0.5 * (img[2:] - img[:-2])
    gy[0] = img[1] - img[0]
    gy[-1] = img[-1] - img[-2]
    return gx, gy


def sobel(img):
    """3x3 Sobel derivatives (lecture 6, Harris step 1: "Sobel filter may be used").

    Separable: smoothing [1, 2, 1]/4 across, derivative [-1, 0, 1]/2 along, so a ramp of slope a
    gives a (same units as `gradients`). Returns (gx, gy)."""
    img = img.astype(np.float32, copy=False)
    smooth = np.array([1.0, 2.0, 1.0], np.float32) / 4.0
    deriv = np.array([-1.0, 0.0, 1.0], np.float32) / 2.0       # correlation: (I[x+1] - I[x-1]) / 2
    gx = correlate1d(correlate1d(img, smooth, 0, "edge"), deriv, 1, "edge")
    gy = correlate1d(correlate1d(img, smooth, 1, "edge"), deriv, 0, "edge")
    return gx, gy


def max_filter(img, size):
    """Maximum over a size x size window (separable), -inf outside the image."""
    r = size // 2
    if r == 0:
        return img.copy()
    H, W = img.shape
    p = np.pad(img, ((0, 0), (r, r)), mode="constant", constant_values=-np.inf)
    m = p[:, 0:W].copy()
    for i in range(1, 2 * r + 1):
        np.maximum(m, p[:, i:i + W], out=m)
    p = np.pad(m, ((r, r), (0, 0)), mode="constant", constant_values=-np.inf)
    out = p[0:H].copy()
    for i in range(1, 2 * r + 1):
        np.maximum(out, p[i:i + H], out=out)
    return out


def min_filter_bool(mask, size):
    """Binary erosion with a size x size square (False outside the image)."""
    r = size // 2
    if r == 0:
        return mask.copy()
    H, W = mask.shape
    p = np.pad(mask, ((0, 0), (r, r)), mode="constant", constant_values=False)
    m = p[:, 0:W].copy()
    for i in range(1, 2 * r + 1):
        m &= p[:, i:i + W]
    p = np.pad(m, ((r, r), (0, 0)), mode="constant", constant_values=False)
    out = p[0:H].copy()
    for i in range(1, 2 * r + 1):
        out &= p[i:i + H]
    return out


def bilinear_sample(img, x, y):
    """Sample `img` at float positions (x, y) with bilinear interpolation.

    Returns (values, valid). Positions outside [0, W-1] x [0, H-1] are marked invalid and their
    values are taken from the clamped position (callers should mask them).
    """
    H, W = img.shape[:2]
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    valid = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xc = np.clip(x, 0, W - 1)
    yc = np.clip(y, 0, H - 1)
    x0 = np.floor(xc).astype(np.int64)
    y0 = np.floor(yc).astype(np.int64)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    fx = (xc - x0).astype(np.float32)
    fy = (yc - y0).astype(np.float32)
    if img.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    v = ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x1]
         + (1 - fx) * fy * img[y1, x0] + fx * fy * img[y1, x1])
    return v.astype(np.float32), valid


def nearest_sample(img, x, y):
    """Sample `img` at the nearest pixel of (x, y). Returns (values, valid)."""
    H, W = img.shape[:2]
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    valid = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xi = np.clip(np.floor(x + 0.5), 0, W - 1).astype(np.int64)
    yi = np.clip(np.floor(y + 0.5), 0, H - 1).astype(np.int64)
    return img[yi, xi].astype(np.float32), valid


def upsample2x(img):
    """Double the size with bilinear interpolation: output pixel (2x, 2y) is input pixel (x, y)."""
    H, W = img.shape[:2]
    ys = np.arange(2 * H - 1, dtype=np.float64) / 2.0
    xs = np.arange(2 * W - 1, dtype=np.float64) / 2.0
    X, Y = np.meshgrid(xs, ys)
    v, _ = bilinear_sample(img, X, Y)
    return v


def downscale_for_preview(img, max_side):
    """Shrink an image for previews/figures by box averaging (integer factor). No resampling library."""
    H, W = img.shape[:2]
    f = int(np.ceil(max(H, W) / float(max_side)))
    if f <= 1:
        return img
    h2, w2 = H // f, W // f
    c = img[:h2 * f, :w2 * f]
    if img.ndim == 3:
        return c.reshape(h2, f, w2, f, img.shape[2]).mean(axis=(1, 3)).astype(img.dtype)
    return c.reshape(h2, f, w2, f).mean(axis=(1, 3)).astype(img.dtype)
