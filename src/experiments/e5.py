"""E5 Warping: forward vs inverse, nearest vs bilinear - number of holes.

The pipeline homographies of set1_default are chained to the pipeline reference frame; each frame
is warped onto the same canvas with each of the 4 methods. A hole is a canvas pixel inside the
frame's footprint (inverse image inside the source frame, eroded by `hole_margin` px) that received
no value. Holes are counted from coverage masks, never from pixel colours.
"""
import numpy as np

from .. import plots, warping
from ..blending import composite
from ..chaining import chain_to_reference, resolve_reference
from ..imgproc import downscale_for_preview
from ..pipeline import frame_centre_on_canvas, write_rgb
from .common import pipeline_homographies, crop

METHODS = [("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear")]


def run(ctx):
    e = ctx.ecfg
    fs = ctx.frameset("set1_default")
    res, Hp, _ = pipeline_homographies(ctx, fs)
    n = len(fs)
    ref = resolve_reference(ctx.cfg["reference"], n)
    Hs = chain_to_reference(Hp, ref)
    sizes = [fs.size(i) for i in range(n)]
    cv = warping.compute_canvas(Hs, sizes, ctx.cfg["canvas"]["max_side"], ref)
    W, H = cv["width"], cv["height"]
    margin = e.get("hole_margin", 1)
    images = [fs.rgb(i) for i in range(n)]
    rows, per_frame, warped_all = [], [], {}
    import time
    for method, interp in METHODS:
        name = f"{method}/{interp}"
        tot_h, tot_fp, t0 = 0, 0, time.time()
        ws = []
        for j in range(n):
            Hc = cv["to_canvas"][j]
            if Hc is None:
                ws.append(None)
                continue
            w = warping.warp(images[j], Hc, W, H, method, interp)
            ws.append(w)
            if w is None:
                continue
            nh, holes = warping.count_holes(w, margin)
            fp = int(w.footprint.sum())
            tot_h += nh
            tot_fp += fp
            per_frame.append({"method": name, "frame": j, "holes": nh, "footprint_px": fp,
                              "hole_fraction": nh / fp if fp else None,
                              "area_stretch": warping.area_stretch(Hs[j], *sizes[j])})
        rows.append({"method": name, "holes_total": tot_h, "footprint_px_total": tot_fp,
                     "hole_fraction": tot_h / tot_fp if tot_fp else None, "time_s": time.time() - t0})
        warped_all[name] = ws
    o = ctx.out
    o.save_table("table_holes", rows, ["method", "holes_total", "footprint_px_total", "hole_fraction", "time_s"],
                 title=f"Holes inside the warped footprints (all {n} frames, reference frame {ref}, margin {margin} px)")
    o.save_table("table_holes_per_frame", per_frame, ["method", "frame", "holes", "footprint_px", "hole_fraction",
                                                      "area_stretch"], title="Per frame")
    o.save_raw("raw_per_frame.csv", per_frame)
    o.add_figure(plots.grouped_bar([r["method"] for r in rows], {"holes": [r["holes_total"] for r in rows]},
                                   "Holes per warping method", "holes (pixels)", o.path("fig_holes.png"), ctx.banner,
                                   annotate=True), "total holes")
    # zoomed crops: the frame with the most forward-nearest holes, and the least stretched
    # non-reference frame that still has holes (shows the hole pattern, not only an empty area)
    fn = [p for p in per_frame if p["method"] == "forward/nearest" and p["frame"] != ref]
    picks = []
    if fn:
        picks.append(max(fn, key=lambda p: p["holes"])["frame"])
        with_holes = [p for p in fn if p["holes"] > 0 and p["frame"] not in picks]
        if with_holes:
            picks.append(min(with_holes, key=lambda p: p["area_stretch"] if np.isfinite(p["area_stretch"]) else 1e9)["frame"])
    size = e.get("zoom_size", 120)
    tiles, titles = [], []
    for j in picks:
        w0 = warped_all["forward/nearest"][j]
        if w0 is None:
            continue
        _, holes = warping.count_holes(w0, margin)
        ys, xs = np.nonzero(holes)
        cy, cx = (int(np.median(ys)), int(np.median(xs))) if len(xs) else (w0.mask.shape[0] // 2, w0.mask.shape[1] // 2)
        stretch = next(p["area_stretch"] for p in per_frame if p["frame"] == j)
        for name in [f"{m}/{i}" for m, i in METHODS]:
            w = warped_all[name][j]
            if w is None:
                continue
            gx, gy = cx + w0.x0 - w.x0, cy + w0.y0 - w.y0
            img = w.data.copy()
            _, hm = warping.count_holes(w, margin)
            img[hm] = np.array([1.0, 0.0, 0.0], np.float32)
            c, _ = crop(img, gx, gy, size)
            tiles.append(c)
            titles.append(f"frame {j} (stretch {stretch:.2g}) {name}: {int(hm.sum())} holes")
    if tiles:
        o.add_figure(plots.image_grid(tiles, titles, o.path("fig_zoom_holes.png"), 4, ctx.banner,
                                      f"Frames warped into reference frame {ref}, zoomed {size} px crops (holes in red)"),
                     f"zoomed crops of frames {picks}; holes in red")
    if e.get("render_panoramas", True):
        cents = [None if cv["to_canvas"][k] is None else frame_centre_on_canvas(cv["to_canvas"][k], *sizes[k])
                 for k in range(n)]
        for name, ws in warped_all.items():
            idx = [k for k in range(n) if ws[k] is not None]
            pano, _ = composite([ws[k] for k in idx], [cents[k] for k in idx], W, H, ctx.cfg["blending"]["band"])
            write_rgb(o.path(f"panorama_{name.replace('/', '_')}.jpg"), downscale_for_preview(pano, 2400))
    o.write_notes([f"canvas {W}x{H} (clipped: {cv['clipped']}), reference frame {ref}, hole margin {margin} px",
                   "holes are counted from coverage masks inside the inverse-mapped footprint"],
                  ["Prediction (from logs/predictions.md)",
                   "Where do holes appear (which frames, which part of a frame) and why there?",
                   "Why does inverse warping not produce holes, and what does bilinear add over nearest?"])
