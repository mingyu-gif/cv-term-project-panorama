"""E8 Reference frame: first vs middle - area stretch of the end frames, canvas size.

area stretch of frame j = area of its projected quadrilateral (outer pixel edges) in the reference
frame / its original area (w x h); 1 = no change; inf = part of the frame lies behind the reference
plane, so its projection is unbounded. Canvas size = bounding box of all projected frames (before
clipping to canvas.max_side; the clipped size actually rendered is reported separately).
"""
import cv2
import numpy as np

from .. import plots, warping
from ..chaining import chain_to_reference, resolve_reference
from ..imgproc import downscale_for_preview
from ..pipeline import stitch, write_rgb
from .common import pipeline_homographies


def run(ctx):
    e = ctx.ecfg
    fs = ctx.frameset("set1_default", min_frames=3)
    res, Hp, _ = pipeline_homographies(ctx, fs)
    n = len(fs)
    sizes = [fs.size(i) for i in range(n)]
    images = [fs.rgb(i) for i in range(n)] if e.get("render", True) else None
    rows, per = [], []
    previews = []
    for spec in e.get("references", ["first", "middle"]):
        ref = resolve_reference(spec, n)
        Hs = chain_to_reference(Hp, ref)
        cv = warping.compute_canvas(Hs, sizes, ctx.cfg["canvas"]["max_side"], ref)
        st = [warping.area_stretch(H, *sizes[j]) if H is not None else None for j, H in enumerate(Hs)]
        for j, s in enumerate(st):
            per.append({"reference": spec, "frame": j, "area_stretch": s})
        fb = cv["full_bounds"]
        full_w, full_h = fb["width"], fb["height"]
        rows.append({"reference": spec, "ref_index": ref,
                     "canvas_w": full_w, "canvas_h": full_h,
                     "canvas_megapixels": (full_w * full_h / 1e6) if np.isfinite(full_w) else float("inf"),
                     "unbounded": cv["unbounded"], "rendered_w": cv["width"], "rendered_h": cv["height"],
                     "clipped_for_rendering": cv["clipped"],
                     "stretch_first_frame": st[0], "stretch_last_frame": st[-1],
                     "stretch_max": max([s for s in st if s is not None], default=None)})
        if images is not None:
            out = stitch(images, Hp, ctx.cfg, reference=ref)
            pano = out["panorama"]
            write_rgb(ctx.out.path(f"panorama_ref_{spec}.jpg"), downscale_for_preview(pano, 3000))
            # outline every frame on a preview
            prev = np.clip(pano * 255, 0, 255).astype(np.uint8).copy()
            for j in range(n):
                Hc = out["canvas"]["to_canvas"][j]
                if Hc is None:
                    continue
                xy, ww = warping.map_points(Hc, warping.frame_boundary(*sizes[j], 32))
                ok = np.all(np.isfinite(xy), axis=1)
                if ok.sum() > 2:
                    cv2.polylines(prev, [np.round(xy[ok]).astype(np.int32)], True, (255, 80, 0),
                                  max(2, int(max(prev.shape) / 800)))
            # show only the part of the canvas that received pixels (the numbers above are unaffected)
            filled_r, filled_c = np.nonzero(out["mask"])
            if len(filled_r):
                prev = prev[max(0, filled_r.min() - 20):filled_r.max() + 21,
                            max(0, filled_c.min() - 20):filled_c.max() + 21]
            previews.append((downscale_for_preview(prev.astype(np.float32) / 255.0, 1600),
                             f"reference = {spec} (frame {ref}); rendered {cv['width']}x{cv['height']}"
                             + (" (clipped)" if cv["clipped"] else "") + "; cropped to the filled area"))
    o = ctx.out
    o.save_table("table_reference", rows, ["reference", "ref_index", "canvas_w", "canvas_h", "canvas_megapixels",
                                           "unbounded", "rendered_w", "rendered_h", "clipped_for_rendering",
                                           "stretch_first_frame", "stretch_last_frame", "stretch_max"],
                 title="Reference frame choice (area stretch = projected area / original area)")
    o.save_table("table_stretch_per_frame", per, ["reference", "frame", "area_stretch"], title="Per frame")
    o.save_raw("raw.json", {"summary": rows, "per_frame": per})
    refs = [r["reference"] for r in rows]
    finite = lambda v: v if (v is not None and np.isfinite(v)) else None
    o.add_figure(plots.line_plot(list(range(n)), {f"reference {s}": [finite(p["area_stretch"]) for p in per
                                                                      if p["reference"] == s] for s in refs},
                                 "Area stretch of every frame", "frame index", "projected / original area (log)",
                                 o.path("fig_stretch.png"), ctx.banner, log=True),
                 "area stretch per frame (unbounded frames are missing points)")
    if previews:
        o.add_figure(plots.image_grid([p[0] for p in previews], [p[1] for p in previews], o.path("fig_panoramas.png"),
                                      1, ctx.banner, cell=8), "panoramas with frame outlines")
    o.write_notes([f"{n} frames; canvas.max_side = {ctx.cfg['canvas']['max_side']} px for rendering"],
                  ["Prediction (from logs/predictions.md)",
                   "Why does the stretch grow toward the far end with the first frame as reference?",
                   "What limits a planar panorama of a 60-80 degree sweep?"])
