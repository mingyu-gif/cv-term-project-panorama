"""E3 Homography: 4-point RANSAC model vs refit on all inliers, with / without coordinate
normalisation - reprojection error on five hand-marked check points per adjacent pair.

For every pair and every seed, RANSAC runs once per normalisation setting (same samples for the
same seed); the 4-point model is the best sample's H, the refit model is the DLT on all of its
inliers. The check-point error is the mean ||pi(H (x, y)) - (x', y')|| over the pair's points.
The condition number of A^T A in the refit (largest / second-smallest eigenvalue) is reported as a
measured reason for differences (assignment hint: pixel coordinates in the hundreds and the scale of
the columns of A).
"""
import numpy as np

from .. import checkpoints as cpmod, plots
from ..homography import ransac_homography, dlt, reprojection_errors
from ..matching import match_descriptors
from .common import mean_or_none, std_or_none

CONDS = [("4pt", True), ("4pt", False), ("refit", True), ("refit", False)]


def cname(model, norm):
    return f"{model} / {'normalized' if norm else 'raw pixels'}"


def run(ctx):
    e = ctx.ecfg
    fs = ctx.frameset("set1_default")
    cp, issues = ctx.checkpoints("set1_default", fs)
    have_cp = cp is not None and not issues
    if not have_cp:
        ctx.defer("requires_manual_annotation",
                  "check-point reprojection errors need data/checkpoints/set1_default.json"
                  + (f" ({issues[:3]})" if cp is not None else ""),
                  "python main.py --annotate --frames set1_default")
    feats = ctx.features(fs)
    rc = ctx.cfg["ransac"]
    seeds = e.get("seeds", list(range(10)))
    ratio = ctx.cfg["matching"]["ratio"]
    rows = []
    for i in range(len(fs) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        m = match_descriptors(da, db, ratio)
        src, dst = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
        key = cpmod.pair_key(i)
        pts = cp.get(key) if have_cp else None
        for norm in (True, False):
            for s in seeds:
                r = ransac_homography(src, dst, rc["iterations"], rc["tau"], True, norm, s)
                cond = None
                if r["inliers_sample"].sum() >= 4:
                    _, info = dlt(src[r["inliers_sample"]], dst[r["inliers_sample"]], norm, return_info=True)
                    cond = info.get("cond_AtA")
                for model in ("4pt", "refit"):
                    H = r["H_sample"] if model == "4pt" else r["H"]
                    inl = r["inliers_sample"] if model == "4pt" else r["inliers"]
                    row = {"pair": key, "condition": cname(model, norm), "model": model, "normalized": norm,
                           "seed": s, "matches": len(m),
                           "inliers": r["n_inliers_sample"] if model == "4pt" else r["n_inliers"],
                           "inlier_residual_mean_px": (float(np.mean(reprojection_errors(H, src[inl], dst[inl])))
                                                       if H is not None and inl.any() else None),
                           "cond_AtA_refit": cond if model == "refit" else None, "status": r["status"]}
                    if pts is not None:
                        err = cpmod.errors(H, pts)
                        row["checkpoint_err_mean_px"] = float(np.mean(err))
                        row["checkpoint_err_max_px"] = float(np.max(err))
                        row["checkpoint_errs_px"] = err.round(4).tolist()
                    rows.append(row)
    agg = []
    for model, norm in CONDS:
        rr = [r for r in rows if r["model"] == model and r["normalized"] == norm]
        per_pair = {}
        for r in rr:
            per_pair.setdefault(r["pair"], []).append(r.get("checkpoint_err_mean_px"))
        pair_means = [mean_or_none(v) for v in per_pair.values()]
        agg.append({"condition": cname(model, norm),
                    "checkpoint_err_mean_px": mean_or_none(pair_means) if have_cp else None,
                    "checkpoint_err_worst_pair_px": max([p for p in pair_means if p is not None], default=None)
                    if have_cp else None,
                    "std_over_seeds_px": mean_or_none([std_or_none(v) for v in per_pair.values()]) if have_cp else None,
                    "inliers_mean": mean_or_none([r["inliers"] for r in rr]),
                    "inlier_residual_mean_px": mean_or_none([r["inlier_residual_mean_px"] for r in rr]),
                    "cond_AtA_refit_median": (float(np.median([r["cond_AtA_refit"] for r in rr if r["cond_AtA_refit"]]))
                                            if model == "refit" and any(r["cond_AtA_refit"] for r in rr) else None)})
    o = ctx.out
    o.save_table("table_conditions", agg, ["condition", "checkpoint_err_mean_px", "checkpoint_err_worst_pair_px",
                                           "std_over_seeds_px", "inliers_mean", "inlier_residual_mean_px",
                                           "cond_AtA_refit_median"],
                 title=f"Homography conditions (mean over {len(fs) - 1} pairs and {len(seeds)} seeds)")
    pp_rows = []
    for i in range(len(fs) - 1):
        key = cpmod.pair_key(i)
        row = {"pair": key}
        for model, norm in CONDS:
            v = [r.get("checkpoint_err_mean_px") for r in rows if r["pair"] == key and r["model"] == model
                 and r["normalized"] == norm]
            row[cname(model, norm)] = mean_or_none(v)
        pp_rows.append(row)
    o.save_table("table_per_pair", pp_rows, ["pair"] + [cname(*c) for c in CONDS],
                 title="Mean check-point reprojection error per pair (px)")
    o.save_raw("raw_runs.csv", rows)
    if have_cp:
        # error at every hand-marked point (refit / normalized, mean over seeds) with its position
        pt_rows = []
        for i in range(len(fs) - 1):
            key = cpmod.pair_key(i)
            errs = np.array([r["checkpoint_errs_px"] for r in rows if r["pair"] == key and r["model"] == "refit"
                             and r["normalized"]])
            for k, (x, y, x2, y2) in enumerate(cp[key]):
                pt_rows.append({"pair": key, "point": k + 1, "x": round(float(x), 1), "y": round(float(y), 1),
                                "err_refit_normalized_px": float(errs[:, k].mean())})
        o.save_table("table_points", pt_rows, ["pair", "point", "x", "y", "err_refit_normalized_px"],
                     title="Error at each hand-marked point (x, y in the first frame; y grows downwards)")
    if have_cp:
        o.add_figure(plots.grouped_bar([r["pair"] for r in pp_rows], {cname(*c): [r[cname(*c)] for r in pp_rows]
                                                                      for c in CONDS},
                                       "Check-point reprojection error per pair", "mean error (px)",
                                       o.path("fig_error_per_pair.png"), ctx.banner), "error per pair")
        o.add_figure(plots.grouped_bar([a["condition"] for a in agg],
                                       {"mean check-point error": [a["checkpoint_err_mean_px"] for a in agg]},
                                       "Mean check-point error by condition", "px", o.path("fig_error_summary.png"),
                                       ctx.banner, annotate=True), "summary")
    else:
        o.add_figure(plots.grouped_bar([a["condition"] for a in agg], {"inliers": [a["inliers_mean"] for a in agg]},
                                       "Inliers by condition (check points missing: no error yet)", "inliers",
                                       o.path("fig_inliers.png"), ctx.banner), "inliers (placeholder until check points exist)")
    o.write_notes([f"RANSAC {rc['iterations']} iterations, tau {rc['tau']} px, ratio {ratio}, seeds {seeds}",
                   "check-point errors: " + ("computed from data/checkpoints/set1_default.json" if have_cp
                                             else "NOT computed (check points missing)")],
                  ["Prediction (from logs/predictions.md)",
                   "Why does refitting on all inliers change the error (or not)?",
                   "What does normalisation do to the DLT matrix (see cond_AtA) and to the 4-point vs refit models?"])
