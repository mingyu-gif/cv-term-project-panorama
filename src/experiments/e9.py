"""E9 Parallax: the same pipeline on Set 2 (walking sideways with an object within 1 m) - where and
how it breaks. Failure is the expected outcome; it is analysed, not hidden.

Per adjacent pair:
  * matches / RANSAC inliers of the single homography; residual of every match under it
  * a second homography fitted by RANSAC to the outliers of the first ("two-layer test"): many
    inliers for a clearly different H means the scene needs more than one plane
  * displacement |p2 - p1| of inliers vs outliers (near points move more under translation)
  * spatial maps of inliers / second-layer inliers / remaining outliers
  * overlap difference |I1 - H(I2)| after warping with the single H (where it misaligns)
Optional: data/checkpoints/set2_default_nearfar.json (hand-marked near/far points) -> error of the
single H on near vs far points.
"""
import numpy as np

from .. import checkpoints as cpmod, plots, warping
from ..blending import luminance, place
from ..homography import ransac_homography, reprojection_errors, project
from ..imgproc import downscale_for_preview
from ..pipeline import stitch, write_rgb
from .common import pipeline_homographies


def run(ctx):
    e = ctx.ecfg
    name = e.get("frames_set", "set2_default")
    fs = ctx.frameset(name)
    res, Hp, feats = pipeline_homographies(ctx, fs)
    rc = ctx.cfg["ransac"]
    rows, maps = [], []
    for i, r in enumerate(res):
        row = {"pair": f"{i}-{i + 1}", "matches": r["n_matches"], "inliers": r["n_inliers"],
               "inlier_ratio": r["n_inliers"] / r["n_matches"] if r["n_matches"] else None, "status": r["status"]}
        src, dst = r["src"], r["dst"]
        if r["H"] is not None and len(src):
            err = reprojection_errors(r["H"], src, dst)
            inl = r["inliers"]
            disp = np.linalg.norm(dst - src, axis=1)
            row.update(residual_median_inliers=float(np.median(err[inl])) if inl.any() else None,
                       residual_median_outliers=float(np.median(err[~inl][np.isfinite(err[~inl])])) if (~inl).any() else None,
                       displacement_median_inliers=float(np.median(disp[inl])) if inl.any() else None,
                       displacement_median_outliers=float(np.median(disp[~inl])) if (~inl).any() else None)
            out_idx = np.nonzero(~inl)[0]
            second = np.zeros(len(src), bool)
            if len(out_idx) >= e.get("second_layer_min_matches", 12):
                r2 = ransac_homography(src[out_idx], dst[out_idx], rc["iterations"], rc["tau"], rc["refit"],
                                       rc["normalize"], rc["seed"] + 1)
                if r2["H"] is not None:
                    second[out_idx[r2["inliers"]]] = True
                    w, h = fs.size(i)
                    c = warping.frame_corners(w, h)
                    row["second_layer_inliers"] = r2["n_inliers"]
                    row["H1_vs_H2_corner_diff_px"] = float(np.nanmean(np.linalg.norm(project(r["H"], c) - project(r2["H"], c), axis=1)))
            row.setdefault("second_layer_inliers", 0)
            maps.append((i, src, inl, second, err, disp))
        rows.append(row)
    # optional hand-marked near/far points
    nf = cpmod.load_nearfar(ctx.ws.checkpoints / f"{name}_nearfar.json")
    nf_rows = []
    if nf:
        for i, r in enumerate(res):
            key = cpmod.pair_key(i)
            if key not in nf or r["H"] is None:
                continue
            for lab, pts in nf[key].items():
                if len(pts):
                    nf_rows.append({"pair": key, "layer": lab, "points": len(pts),
                                    "single_H_error_mean_px": float(np.mean(cpmod.errors(r["H"], pts)))})
    o = ctx.out
    o.save_table("table_pairs", rows, ["pair", "matches", "inliers", "inlier_ratio", "second_layer_inliers",
                                       "H1_vs_H2_corner_diff_px", "residual_median_inliers", "residual_median_outliers",
                                       "displacement_median_inliers", "displacement_median_outliers", "status"],
                 title="Set 2 with the single-homography pipeline")
    if nf_rows:
        o.save_table("table_nearfar", nf_rows, ["pair", "layer", "points", "single_H_error_mean_px"],
                     title="Hand-marked near vs far points under the single homography")
    o.save_raw("raw_pairs.json", {"pairs": rows, "nearfar": nf_rows,
                                  "H": [None if H is None else H.tolist() for H in Hp]})
    import matplotlib.pyplot as plt
    for i, src, inl, second, err, disp in maps[: e.get("max_pair_figures", 4)]:
        g = fs.gray(i)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        ax = axes[0]
        ax.imshow(g, cmap="gray")
        other = ~inl & ~second
        ax.scatter(src[other, 0], src[other, 1], s=6, c=plots.CRITICAL, label=f"outliers ({other.sum()})")
        ax.scatter(src[second, 0], src[second, 1], s=6, c=plots.color(1), label=f"2nd homography ({second.sum()})")
        ax.scatter(src[inl, 0], src[inl, 1], s=6, c=plots.color(0), label=f"inliers of H ({inl.sum()})")
        ax.set_title(f"pair {i}-{i + 1}: where the single homography holds", loc="left")
        ax.axis("off")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.02), ncol=3, fontsize=7)
        ax = axes[1]
        bins = np.linspace(0, max(1.0, float(np.percentile(disp, 99.5))), 50)   # shared bins for both groups
        ax.hist(np.clip(disp[inl], 0, bins[-1]), bins=bins, color=plots.color(0), alpha=0.8, label="inliers")
        if (~inl).any():
            ax.hist(np.clip(disp[~inl], 0, bins[-1]), bins=bins, color=plots.CRITICAL, alpha=0.6, label="outliers")
        ax.set_xlabel("displacement |p2 - p1| (px)")
        ax.set_ylabel("matches")
        ax.set_title("motion of matched points", loc="left")
        ax.legend()
        o.add_figure(plots.save(fig, o.path(f"fig_pair_{i:02d}_layers.png"), ctx.banner),
                     f"pair {i}-{i + 1}: inlier map and displacement histogram")
    # overlap difference after warping with the single H (first usable pair)
    for i, r in enumerate(res):
        if r["H"] is None:
            continue
        a, b = fs.rgb(i), fs.rgb(i + 1)
        cv = warping.compute_canvas([np.eye(3), np.linalg.inv(r["H"])], [fs.size(i), fs.size(i + 1)],
                                    ctx.cfg["canvas"]["max_side"], 0)
        wa = warping.warp(a, cv["to_canvas"][0], cv["width"], cv["height"])
        wb = warping.warp(b, cv["to_canvas"][1], cv["width"], cv["height"])
        if wa is None or wb is None:
            continue
        region = (min(wa.x0, wb.x0), min(wa.y0, wb.y0), max(wa.x0 + wa.mask.shape[1], wb.x0 + wb.mask.shape[1]),
                  max(wa.y0 + wa.mask.shape[0], wb.y0 + wb.mask.shape[0]))
        A, MA = place(wa, region)
        B, MB = place(wb, region)
        ov = MA & MB
        diff = np.abs(luminance(A) - luminance(B)) * ov
        blend = np.where(ov[..., None], 0.5 * A + 0.5 * B, A + B)
        o.add_figure(plots.image_grid([downscale_for_preview(blend, 1200), downscale_for_preview(diff, 1200)],
                                      ["50/50 overlay after warping with the single H (double images = parallax)",
                                       "|I1 - H(I2)| in the overlap (bright = misaligned)"],
                                      o.path("fig_overlap_difference.png"), 2, ctx.banner, cell=5),
                     f"pair {i}-{i + 1}: overlay and difference")
        break
    pano_status = {}
    try:
        st = stitch([fs.rgb(i) for i in range(len(fs))], Hp, ctx.cfg)
        write_rgb(o.path("panorama_attempt.jpg"), downscale_for_preview(st["panorama"], 3000))
        pano_status = {"placed_frames": st["placed"], "canvas": [st["canvas"]["width"], st["canvas"]["height"]],
                       "clipped": st["canvas"]["clipped"], "unbounded": st["canvas"]["unbounded"]}
    except Exception as ex:                                   # report the failure mode
        pano_status = {"error": repr(ex)}
    o.save_raw("panorama_attempt.json", pano_status)
    o.write_notes([f"{len(fs)} frames of {name}; panorama attempt: {pano_status}",
                   "near/far hand-marked points: " + ("used" if nf_rows else f"not provided (optional: data/checkpoints/{name}_nearfar.json)")],
                  ["Prediction (from logs/predictions.md)",
                   "Where in the image do the single-homography inliers lie, and where do the outliers lie?",
                   "Which assumption of the homography model does Set 2 violate (plane / pure rotation)?",
                   "What does the 50/50 overlay show around the near object?"])
