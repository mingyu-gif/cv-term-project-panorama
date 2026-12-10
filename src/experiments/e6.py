"""E6 Blending: alpha falling linearly 1 -> 0 across a band centred at the middle of the overlap,
band widths 0 (hard seam), 10, 50, 200 px and the whole overlap - seam visibility and ghosting.

All frames are warped once (pipeline settings); every adjacent pair is blended alone on the
canvas with each band width and measured with blending.blend_metrics (definitions there and in
ASSUMPTIONS.md). The metrics are proxies: always look at the zoomed crops as well.
"""
import numpy as np

from .. import plots, warping
from ..blending import blend_pair, blend_metrics, composite, luminance, parse_band
from ..chaining import chain_to_reference, resolve_reference
from ..imgproc import gaussian_blur, downscale_for_preview
from ..pipeline import frame_centre_on_canvas, write_rgb
from .common import pipeline_homographies, crop, mean_or_none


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
    method, interp = ctx.cfg["warping"]["method"], ctx.cfg["warping"]["interp"]
    images = [fs.rgb(i) for i in range(n)]
    ws = [None if cv["to_canvas"][j] is None else warping.warp(images[j], cv["to_canvas"][j], W, H, method, interp)
          for j in range(n)]
    cents = [None if cv["to_canvas"][j] is None else frame_centre_on_canvas(cv["to_canvas"][j], *sizes[j])
             for j in range(n)]
    bands = [parse_band(b) for b in e.get("bands", [0, 10, 50, 200, "whole"])]
    bname = lambda b: "whole" if b == "whole" else f"{b:g}px"
    rows = []
    focus = e.get("focus_pair", "middle")
    fi = (n - 2) // 2 if focus == "middle" else int(focus)
    crops = {}
    for i in range(n - 1):
        if ws[i] is None or ws[i + 1] is None:
            continue
        for b in bands:
            pr = blend_pair(ws[i], ws[i + 1], cents[i], cents[i + 1], b)
            m = blend_metrics(pr, e.get("strip_halfwidth", 1.5), e.get("ghost_threshold", 0.05))
            rows.append(dict(pair=f"{i}-{i + 1}", band=bname(b), **m))
            if i == fi:
                crops[bname(b)] = pr
    agg = []
    for b in bands:
        rr = [r for r in rows if r["band"] == bname(b)]
        agg.append({"band": bname(b), "pairs": len(rr),
                    "seam_excess_grad": mean_or_none([r["seam_excess_grad"] for r in rr]),
                    "seam_grad_ratio": mean_or_none([r["seam_grad_ratio"] for r in rr]),
                    "ghost_mean": mean_or_none([r["ghost_mean"] for r in rr]),
                    "ghost_area_px": mean_or_none([r["ghost_area_px"] for r in rr]),
                    "misalign_mean": mean_or_none([r["misalign_mean"] for r in rr]),
                    "exposure_diff": mean_or_none([r["exposure_diff"] for r in rr])})
    o = ctx.out
    o.save_table("table_bands", agg, ["band", "pairs", "seam_excess_grad", "seam_grad_ratio", "ghost_mean",
                                      "ghost_area_px", "misalign_mean", "exposure_diff"],
                 title="Blending band widths (mean over adjacent pairs; misalign/exposure do not depend on the band)")
    o.save_table("table_per_pair", rows, ["pair", "band", "overlap_px", "strip_px", "seam_excess_grad",
                                          "seam_grad_ratio", "ghost_mean", "ghost_area_px", "misalign_mean",
                                          "exposure_diff"], title="Per pair")
    o.save_raw("raw_per_pair.csv", rows)
    cats = [a["band"] for a in agg]
    o.add_figure(plots.grouped_bar(cats, {"seam excess gradient": [a["seam_excess_grad"] for a in agg]},
                                   "Seam visibility", "mean |grad| added on the seam line", o.path("fig_seam.png"),
                                   ctx.banner, annotate=True), "seam visibility proxy")
    o.add_figure(plots.grouped_bar(cats, {"ghosting": [a["ghost_mean"] for a in agg]}, "Ghosting",
                                   "mean 4a(1-a)|I1-I2| over the overlap", o.path("fig_ghost.png"), ctx.banner,
                                   annotate=True), "ghosting proxy")
    if crops:
        size = e.get("crop_size", 160)
        any_pr = next(iter(crops.values()))
        ov = any_pr["overlap"]
        # most misaligned place NEAR THE SEAM (where the band widths differ), away from the overlap border
        from ..imgproc import min_filter_bool
        core = min_filter_bool(ov, 2 * e.get("crop_border_px", 25) + 1)
        near_seam = core & (np.abs(np.nan_to_num(any_pr["dmid"], nan=1e9)) <= e.get("crop_seam_halfwidth", 100))
        d = np.abs(luminance(any_pr["I1"]) - luminance(any_pr["I2"])) * ov
        d = gaussian_blur(d, 4.0) * (near_seam if near_seam.any() else ov)
        yy, xx = np.unravel_index(int(np.argmax(d)), d.shape)
        dm = np.nan_to_num(np.abs(any_pr["dmid"]), nan=1e9)
        ys, xs = np.nonzero((dm < 1.0) & ov)
        k = len(ys) // 2
        locs = [("most misaligned near seam", xx, yy)] + ([("seam centre", xs[k], ys[k])] if len(ys) else [])
        tiles, titles = [], []
        for lname, cx, cy in locs:
            for b in bands:
                c, _ = crop(any_pr["blended"] if bname(b) not in crops else crops[bname(b)]["blended"], cx, cy, size)
                tiles.append(c)
                titles.append(f"{lname} | band {bname(b)}")
        o.add_figure(plots.image_grid(tiles, titles, o.path("fig_zoom_crops.png"), len(bands), ctx.banner,
                                      f"Pair {fi}-{fi + 1}: zoomed {size}px crops"),
                     "zoomed crops (rows: location, columns: band width)")
    if e.get("render_panoramas", True):
        idx = [k for k in range(n) if ws[k] is not None]
        for b in bands:
            pano, _ = composite([ws[k] for k in idx], [cents[k] for k in idx], W, H, b)
            write_rgb(o.path(f"panorama_band_{bname(b)}.jpg"), downscale_for_preview(pano, 2400))
    o.write_notes([f"{method}/{interp} warping, reference frame {ref}; metrics defined in src/blending.py",
                   "seam_excess_grad > 0: the blend adds an edge on the seam line; ghost_mean: mixing of disagreeing content"],
                  ["Prediction (from logs/predictions.md)",
                   "What do the zoomed crops show for each band (seam, double edges)?",
                   "How do misalignment and exposure differences explain the trade-off?"])
