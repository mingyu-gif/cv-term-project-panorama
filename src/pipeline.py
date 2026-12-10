"""The panorama pipeline: frames -> features -> pairwise H (RANSAC) -> chain -> warp -> blend.

Every step calls the NumPy implementations in this package. OpenCV appears only for reading and
writing images and for colour conversion.
"""
import glob
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from . import detection, description, matching, homography, chaining, warping, blending
from .imgproc import downscale_for_preview
from .reporting import save_json, source_hash, file_hash
from .sift_variants import DESCRIPTOR_IMPROVEMENTS, validate


# --------------------------------------------------------------------------------------------
# frames
# --------------------------------------------------------------------------------------------
def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def read_gray_u8(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def write_rgb(path, rgb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.nan_to_num(rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if u8.ndim == 3:
        u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if path.suffix.lower() in (".jpg", ".jpeg") else []
    if not cv2.imwrite(str(path), u8, params):
        raise IOError(f"cannot write {path}")
    return str(path)


class FrameSet:
    """Frames extracted by extract_frames.py: frame_000.jpg ... plus summary.json."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.files = sorted(glob.glob(str(self.dir / "frame_*.jpg")) + glob.glob(str(self.dir / "frame_*.png")))
        self.summary = None
        sp = self.dir / "summary.json"
        if sp.exists():
            with open(sp, encoding="utf-8") as f:
                self.summary = json.load(f)
        self._gray = {}

    def __len__(self):
        return len(self.files)

    @property
    def exists(self):
        return len(self.files) > 0

    def name(self, i):
        return os.path.basename(self.files[i])

    def src_frames(self):
        """Original video frame index of each saved frame (from summary.json), or None."""
        if not self.summary:
            return None
        m = {s["file"]: s["src_frame"] for s in self.summary.get("saved", [])}
        return [m.get(self.name(i)) for i in range(len(self))]

    def rgb(self, i):
        return read_rgb(self.files[i])

    def gray_u8(self, i):
        return read_gray_u8(self.files[i])

    def gray(self, i):
        if i not in self._gray:
            self._gray[i] = self.gray_u8(i).astype(np.float32) / 255.0
        return self._gray[i]

    def size(self, i):
        g = self.gray(i)
        return g.shape[1], g.shape[0]


# --------------------------------------------------------------------------------------------
# features (with an on-disk cache keyed by image content, settings and source code)
# --------------------------------------------------------------------------------------------
def feature_settings(cfg, detector=None):
    det = detector or cfg.get("detector", "sift")
    imp = validate(cfg["sift"].get("improvements") or [])
    if det == "sift":
        return {"detector": "sift", "sift": cfg["sift"], "improvements": imp}
    if det == "harris":
        return {"detector": "harris", "harris": cfg["harris"],
                "improvements": [i for i in imp if i in DESCRIPTOR_IMPROVEMENTS]}
    raise ValueError(f"unknown detector {det!r}")


def extract_features(gray, settings):
    """gray float [0, 1] -> (Keypoints with angle, descriptors (N, 128))."""
    if settings["detector"] == "sift":
        kps, ss = detection.sift_detect(gray, settings["sift"])
    else:
        kps, ss = detection.harris_detect(gray, settings["harris"])
    kps, desc = description.sift_describe(kps, ss, settings["improvements"])
    ss.release()
    return kps, desc


_KP_FIELDS = ("x", "y", "sigma", "octave", "level", "level_f", "xo", "yo", "response", "angle")


class FeatureCache:
    def __init__(self, directory, enabled=True):
        self.dir = Path(directory)
        self.enabled = enabled
        self._src = source_hash([Path(__file__).parent / f for f in
                                 ("imgproc.py", "detection.py", "description.py", "pipeline.py")])

    def _key(self, image_key, settings):
        h = hashlib.sha1(json.dumps(settings, sort_keys=True).encode() + image_key.encode() + self._src.encode())
        return h.hexdigest()[:20]

    def get(self, gray, settings, image_key=None):
        if not self.enabled or image_key is None:
            return extract_features(gray, settings)
        p = self.dir / f"{self._key(image_key, settings)}.npz"
        if p.exists():
            try:
                z = np.load(p)
                kps = detection.Keypoints(detector=settings["detector"], **{k: z[k] for k in _KP_FIELDS})
                return kps, z["desc"]
            except Exception:
                pass
        kps, desc = extract_features(gray, settings)
        self.dir.mkdir(parents=True, exist_ok=True)
        np.savez(p, desc=desc, **{k: getattr(kps, k) for k in _KP_FIELDS})
        return kps, desc


def frameset_features(fs, settings, cache=None, indices=None):
    out = {}
    for i in (indices if indices is not None else range(len(fs))):
        key = file_hash(fs.files[i])
        g = fs.gray(i)
        out[i] = cache.get(g, settings, key) if cache else extract_features(g, settings)
    return out


# --------------------------------------------------------------------------------------------
# pairwise homographies
# --------------------------------------------------------------------------------------------
def match_pair(fa, fb, ratio):
    (ka, da), (kb, db) = fa, fb
    m, d1, d2 = matching.match_descriptors(da, db, ratio, return_dist=True)
    return m, ka.xy[m[:, 0]] if len(m) else np.zeros((0, 2)), kb.xy[m[:, 1]] if len(m) else np.zeros((0, 2))


def estimate_pair(fa, fb, cfg, ratio=None, ransac=None, keep_trace=False):
    """Match + RANSAC for one ordered pair. H maps frame a -> frame b."""
    r = cfg["ransac"].copy()
    r.update(ransac or {})
    m, src, dst = match_pair(fa, fb, cfg["matching"]["ratio"] if ratio is None else ratio)
    res = homography.ransac_homography(src, dst, r["iterations"], r["tau"], r["refit"], r["normalize"],
                                       r["seed"], keep_trace=keep_trace)
    res["matches"] = m
    res["src"], res["dst"] = src, dst
    return res


def pairwise_homographies(feats, n, cfg, ratio=None, ransac=None):
    results = []
    for i in range(n - 1):
        results.append(estimate_pair(feats[i], feats[i + 1], cfg, ratio, ransac))
    return results


def pair_summary(i, res):
    n_m = res["n_matches"]
    return {"pair": f"{i}-{i + 1}", "matches": n_m, "inliers": res["n_inliers"],
            "inlier_ratio": (res["n_inliers"] / n_m) if n_m else None,
            "inliers_sample_model": res["n_inliers_sample"], "best_iter": res["best_iter"],
            "degenerate_samples": res["n_degenerate"], "status": res["status"]}


# --------------------------------------------------------------------------------------------
# stitching
# --------------------------------------------------------------------------------------------
def frame_centre_on_canvas(H_to_canvas, w, h):
    xy, _ = warping.map_points(H_to_canvas, np.array([[(w - 1) / 2.0, (h - 1) / 2.0]]))
    return xy[0]


def stitch(images, H_pairwise, cfg, reference=None, method=None, interp=None, band=None, keep_warped=False):
    """Warp and blend all frames into the reference frame.

    images: list of RGB float arrays; H_pairwise: list of H_{i->i+1} (None if estimation failed)."""
    n = len(images)
    ref = chaining.resolve_reference(cfg["reference"] if reference is None else reference, n)
    Hs = chaining.chain_to_reference(H_pairwise, ref)
    sizes = [(im.shape[1], im.shape[0]) for im in images]
    canvas = warping.compute_canvas(Hs, sizes, cfg["canvas"]["max_side"], ref)
    W, Hh = canvas["width"], canvas["height"]
    method = method or cfg["warping"]["method"]
    interp = interp or cfg["warping"]["interp"]
    band = cfg["blending"]["band"] if band is None else band
    warped, centres = [], []
    t0 = time.time()
    for j, im in enumerate(images):
        Hc = canvas["to_canvas"][j]
        if Hc is None:
            warped.append(None)
            centres.append(None)
            continue
        warped.append(warping.warp(im, Hc, W, Hh, method, interp))
        centres.append(frame_centre_on_canvas(Hc, *sizes[j]))
    t_warp = time.time() - t0
    t0 = time.time()
    order = [j for j in range(n) if warped[j] is not None]
    pano, mask = blending.composite([warped[j] for j in order], [centres[j] for j in order], W, Hh, band,
                                    images[0].shape[2] if images[0].ndim == 3 else 1)
    t_blend = time.time() - t0
    out = {"panorama": pano, "mask": mask, "canvas": canvas, "H_to_ref": Hs, "reference": ref,
           "placed": order, "centres": centres, "time_warp_s": t_warp, "time_blend_s": t_blend,
           "method": method, "interp": interp, "band": band}
    if keep_warped:
        out["warped"] = warped
    return out


def check_image(img, mask=None):
    """Sanity checks on an output image: finite values, range, size, coverage."""
    finite = bool(np.all(np.isfinite(img)))
    return {"shape": list(img.shape), "dtype": str(img.dtype), "finite": finite,
            "min": float(np.nanmin(img)) if img.size else None, "max": float(np.nanmax(img)) if img.size else None,
            "coverage": float(mask.mean()) if mask is not None and mask.size else None}


def H_list(Hs):
    return [None if H is None else np.asarray(H).tolist() for H in Hs]


def save_panorama_outputs(out_dir, fs, pair_results, st, cfg, prefix="", banner=None, match_figs=True):
    """Write panorama, mask, pairwise/chained H, statistics and match figures."""
    from . import plots
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pano = st["panorama"]
    write_rgb(out_dir / f"{prefix}panorama.png", pano)
    write_rgb(out_dir / f"{prefix}panorama_preview.jpg", downscale_for_preview(pano, 2400))
    cv2.imwrite(str(out_dir / f"{prefix}panorama_mask.png"), st["mask"].astype(np.uint8) * 255)
    pairs = [pair_summary(i, r) for i, r in enumerate(pair_results)]
    save_json(out_dir / f"{prefix}pairwise_H.json", {
        "convention": "H maps frame i to frame i+1 (p_{i+1} ~ H p_i), pixel coordinates of the saved frames",
        "pairs": [dict(p, H=None if r["H"] is None else r["H"].tolist(),
                       H_sample=None if r["H_sample"] is None else r["H_sample"].tolist())
                  for p, r in zip(pairs, pair_results)]})
    save_json(out_dir / f"{prefix}chained_H.json", {
        "convention": "H maps frame j to the reference frame; canvas pixel = T @ H @ p",
        "reference": st["reference"], "T": st["canvas"]["T"].tolist(), "H_to_ref": H_list(st["H_to_ref"]),
        "frames": [fs.name(i) for i in range(len(fs))]})
    cv = st["canvas"]
    stats = {"frames_dir": str(fs.dir), "n_frames": len(fs), "placed_frames": st["placed"],
             "reference": st["reference"], "canvas": {"width": cv["width"], "height": cv["height"],
                                                      "clipped": cv["clipped"], "unbounded": cv["unbounded"],
                                                      "full_bounds": cv["full_bounds"]},
             "warping": {"method": st["method"], "interp": st["interp"]}, "blending": {"band": st["band"]},
             "time_warp_s": st["time_warp_s"], "time_blend_s": st["time_blend_s"],
             "pairs": pairs, "output_check": check_image(pano, st["mask"])}
    save_json(out_dir / f"{prefix}stats.json", stats)
    if match_figs:
        for i, r in enumerate(pair_results):
            if r["n_matches"] == 0:
                continue
            plots.matches_figure(fs.gray(i), fs.gray(i + 1), r["src"], r["dst"], r["inliers"],
                                 out_dir / f"{prefix}matches_{i:02d}-{i + 1:02d}.png",
                                 f"pair {i}-{i + 1}: {r['n_matches']} matches, {r['n_inliers']} RANSAC inliers "
                                 f"(green) / outliers (red)", banner)
    return stats
