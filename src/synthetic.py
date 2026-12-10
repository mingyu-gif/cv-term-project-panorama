"""Synthetic test data with a known answer (NOT project data).

Used only to verify the implementation before the real videos exist. Nothing produced here may be
reported as a result of the assignment's experiments.

* make_texture: an asymmetric texture (shapes at many scales, lines, text, gradients, noise) drawn
  with OpenCV drawing functions (allowed: drawing).
* rotation sequence: a camera rotating about its centre inside a textured cylinder. Frames of a
  purely rotating camera are related exactly by H_{i->j} = K R_j^T R_i K^-1, whatever the scene.
* parallax sequence: a camera translating sideways in front of a far background plane and a near
  textured board; no single homography relates the frames (like Set 2).
Rendering uses a small bilinear lookup (imgproc.bilinear_sample), independent of src/warping.py.
"""
import numpy as np
import cv2

from .imgproc import bilinear_sample, gaussian_blur


def make_texture(width, height, seed=0, n_shapes=None):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.stack([0.35 + 0.25 * np.sin(xx / width * 5.0 + 0.3),
                     0.40 + 0.20 * np.cos(yy / height * 3.0 + xx / width * 2.0),
                     0.45 + 0.20 * np.sin((xx + yy) / (width + height) * 7.0)], axis=2)
    img = np.clip(base * 255, 0, 255).astype(np.uint8).copy()
    n = n_shapes or int(width * height / 2500)
    for _ in range(n):
        kind = rng.integers(0, 6)
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        size = int(np.exp(rng.uniform(np.log(4), np.log(min(width, height) / 6))))
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        if kind == 0:
            cv2.rectangle(img, (x, y), (x + size, y + int(size * rng.uniform(0.3, 1.5))), col, -1)
        elif kind == 1:
            cv2.circle(img, (x, y), max(2, size // 2), col, -1)
        elif kind == 2:
            cv2.ellipse(img, (x, y), (max(2, size // 2), max(1, size // 4)), float(rng.uniform(0, 180)),
                        0, 360, col, -1)
        elif kind == 3:
            pts = (np.array([x, y]) + rng.integers(-size, size, (int(rng.integers(3, 6)), 2))).astype(np.int32)
            cv2.fillPoly(img, [pts], col)
        elif kind == 4:
            cv2.line(img, (x, y), (x + int(rng.integers(-3, 4) * size), y + int(rng.integers(-3, 4) * size)),
                     col, int(rng.integers(1, 4)))
        else:
            txt = "".join(chr(int(c)) for c in rng.integers(65, 91, int(rng.integers(2, 7))))
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.4, 2.5)), col,
                        int(rng.integers(1, 4)), cv2.LINE_AA)
    out = img.astype(np.float32) / 255.0
    out = gaussian_blur(out, 0.7)
    out += rng.normal(0, 0.01, out.shape).astype(np.float32)
    return np.clip(out, 0, 1)


def camera_K(w, h, hfov_deg):
    f = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([[f, 0, (w - 1) / 2.0], [0, f, (h - 1) / 2.0], [0, 0, 1.0]])


def rot(pan_deg=0.0, tilt_deg=0.0, roll_deg=0.0):
    """Camera-to-world rotation: pan about y (right = positive), tilt about x, roll about z."""
    a, b, c = np.radians([pan_deg, tilt_deg, roll_deg])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def gt_homography(K, Ri, Rj):
    """H_{i->j} for a purely rotating camera."""
    H = K @ Rj.T @ Ri @ np.linalg.inv(K)
    return H / H[2, 2]


class CylinderScene:
    """A texture wrapped on a cylinder around the camera (covers pan angles [-span/2, span/2])."""

    def __init__(self, span_deg=170.0, f_tex=900.0, height_ratio=1.1, seed=0):
        self.f = f_tex
        self.th0 = -np.radians(span_deg) / 2.0
        W = int(np.radians(span_deg) * f_tex)
        H = int(2 * height_ratio * 0.5 * f_tex)
        self.tex = make_texture(W, H, seed)

    def render(self, K, R, w, h):
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
        rays = np.stack([xs, ys, np.ones_like(xs)], axis=-1) @ np.linalg.inv(K).T @ R.T
        th = np.arctan2(rays[..., 0], rays[..., 2])
        hh = rays[..., 1] / np.hypot(rays[..., 0], rays[..., 2])
        u = (th - self.th0) * self.f
        v = hh * self.f + (self.tex.shape[0] - 1) / 2.0
        img, _ = bilinear_sample(self.tex, u, v)
        return img


def rotation_sequence(n_frames=3, step_deg=12.0, w=640, h=360, hfov=70.0, seed=0, jitter_deg=0.0,
                      noise=0.005, scene=None):
    """Frames of a camera panning by step_deg per frame, with the exact pairwise homographies.

    Returns dict(frames=[RGB float32], H_pairwise=[H_{i->i+1}], K, R=[...], pans=[...])."""
    rng = np.random.default_rng(seed + 1)
    K = camera_K(w, h, hfov)
    scene = scene or CylinderScene(span_deg=max(120.0, (n_frames - 1) * step_deg + hfov + 30), seed=seed)
    start = -0.5 * (n_frames - 1) * step_deg
    Rs, pans, frames = [], [], []
    for i in range(n_frames):
        pan = start + i * step_deg
        j = rng.normal(0, jitter_deg, 2) if jitter_deg > 0 else (0.0, 0.0)
        R = rot(pan, j[0], j[1])
        img = scene.render(K, R, w, h)
        if noise > 0:
            img = np.clip(img + rng.normal(0, noise, img.shape).astype(np.float32), 0, 1)
        Rs.append(R)
        pans.append(pan)
        frames.append(img)
    Hp = [gt_homography(K, Rs[i], Rs[i + 1]) for i in range(n_frames - 1)]
    return {"frames": frames, "H_pairwise": Hp, "K": K, "R": Rs, "pans": pans, "scene": scene}


class ParallaxScene:
    """Far background plane at z = z_far and a near textured board at z = z_near (metres).
    board = (x0, x1, y0, y1) in metres, y pointing down."""

    def __init__(self, z_far=6.0, z_near=0.8, board=(-2.2, 2.2, -0.08, 0.6), seed=0, px_per_m=500.0):
        # default near layer: a 4.4 m wide board (like a railing/table edge) filling the lower part of
        # the view, so it stays visible during a 2-3 m sideways walk
        self.z_far, self.z_near, self.board = z_far, z_near, board
        self.ppm_far, self.ppm_near = px_per_m / 2.0, px_per_m * 2.0
        self.far = make_texture(int(12 * self.ppm_far), int(6 * self.ppm_far), seed)
        bw, bh = board[1] - board[0], board[3] - board[2]
        self.near = make_texture(int(bw * self.ppm_near), int(bh * self.ppm_near), seed + 7)
        self.near = 1.0 - 0.6 * self.near            # different look from the background

    def render(self, K, cam_x, w, h):
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
        d = np.stack([xs, ys, np.ones_like(xs)], axis=-1) @ np.linalg.inv(K).T
        X = cam_x + d[..., 0] / d[..., 2] * self.z_far
        Y = d[..., 1] / d[..., 2] * self.z_far
        u = (X + 6.0) * self.ppm_far
        v = (Y + 3.0) * self.ppm_far
        img, _ = bilinear_sample(self.far, u, v)
        Xn = cam_x + d[..., 0] / d[..., 2] * self.z_near
        Yn = d[..., 1] / d[..., 2] * self.z_near
        x0, x1, y0, y1 = self.board
        on = (Xn >= x0) & (Xn <= x1) & (Yn >= y0) & (Yn <= y1)
        un = (Xn - x0) * self.ppm_near
        vn = (Yn - y0) * self.ppm_near
        near, _ = bilinear_sample(self.near, un, vn)
        img[on] = near[on]
        return img, on


def parallax_sequence(n_frames=3, step_m=0.3, w=640, h=360, hfov=70.0, seed=0, noise=0.005):
    rng = np.random.default_rng(seed + 3)
    K = camera_K(w, h, hfov)
    scene = ParallaxScene(seed=seed)
    start = -0.5 * (n_frames - 1) * step_m
    frames, near_masks, xs = [], [], []
    for i in range(n_frames):
        cx = start + i * step_m
        img, on = scene.render(K, cx, w, h)
        if noise > 0:
            img = np.clip(img + rng.normal(0, noise, img.shape).astype(np.float32), 0, 1)
        frames.append(img)
        near_masks.append(on)
        xs.append(cx)
    return {"frames": frames, "near_masks": near_masks, "cam_x": xs, "K": K, "scene": scene}
