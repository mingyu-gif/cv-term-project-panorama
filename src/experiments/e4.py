"""E4 RANSAC: 20 / 100 / 500 iterations x tau = 1 / 3 / 10 px - inliers and variance over 10 runs.

Every condition uses the same 10 seeds (so the runs differ only by the setting). Reported per
condition, averaged over the adjacent pairs of set1_default:
  inliers (own tau)        inlier count of the final model with the condition's tau
  std / variance           over the 10 runs (per pair, then averaged)
  inliers@common_tau       matches within `common_tau` px of the final model - comparable across tau
  check-point error        mean reprojection error on the hand-marked points, if they exist
The refit/normalisation settings come from config/pipeline.json unless overridden here.
"""
import numpy as np

from .. import checkpoints as cpmod, plots
from ..homography import ransac_homography, reprojection_errors
from ..matching import match_descriptors
from .common import mean_or_none


def run(ctx):
    e = ctx.ecfg
    fs = ctx.frameset("set1_default")
    cp, issues = ctx.checkpoints("set1_default", fs)
    have_cp = cp is not None and not issues
    if not have_cp:
        ctx.defer("requires_manual_annotation", "check-point error column needs data/checkpoints/set1_default.json",
                  "python main.py --annotate --frames set1_default")
    feats = ctx.features(fs)
    rc = ctx.cfg["ransac"]
    iters_list = e.get("iterations", [20, 100, 500])
    taus = e.get("taus", [1.0, 3.0, 10.0])
    seeds = e.get("seeds", list(range(10)))
    common = e.get("common_tau", 3.0)
    refit = rc["refit"] if e.get("refit", "pipeline") == "pipeline" else bool(e["refit"])
    norm = rc["normalize"]
    ratio = ctx.cfg["matching"]["ratio"]
    pairs = []
    for i in range(len(fs) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        m = match_descriptors(da, db, ratio)
        pairs.append((cpmod.pair_key(i), ka.xy[m[:, 0]], kb.xy[m[:, 1]]))
    rows = []
    for it in iters_list:
        for tau in taus:
            for key, src, dst in pairs:
                for s in seeds:
                    r = ransac_homography(src, dst, it, tau, refit, norm, s)
                    row = {"iterations": it, "tau": tau, "pair": key, "seed": s, "matches": len(src),
                           "inliers": r["n_inliers"], "status": r["status"]}
                    if r["H"] is not None:
                        row["inliers_common_tau"] = int((reprojection_errors(r["H"], src, dst) < common).sum())
                        if have_cp and key in cp:
                            row["checkpoint_err_px"] = float(np.mean(cpmod.errors(r["H"], cp[key])))
                    rows.append(row)
    agg = []
    for it in iters_list:
        for tau in taus:
            sd, var, mean, mc, sdc, ce, ces, fails = [], [], [], [], [], [], [], 0
            for key, _, _ in pairs:
                rr = [r for r in rows if r["iterations"] == it and r["tau"] == tau and r["pair"] == key]
                v = np.array([r["inliers"] for r in rr], float)
                mean.append(v.mean())
                sd.append(v.std(ddof=1) if len(v) > 1 else 0.0)
                var.append(v.var(ddof=1) if len(v) > 1 else 0.0)
                vc = np.array([r.get("inliers_common_tau", np.nan) for r in rr], float)
                mc.append(np.nanmean(vc) if np.isfinite(vc).any() else np.nan)
                sdc.append(np.nanstd(vc, ddof=1) if np.isfinite(vc).sum() > 1 else np.nan)
                c = [r["checkpoint_err_px"] for r in rr if "checkpoint_err_px" in r]
                if c:
                    ce.append(np.mean(c))
                    ces.append(np.std(c, ddof=1) if len(c) > 1 else 0.0)
                fails += sum(r["status"] != "ok" for r in rr)
            agg.append({"iterations": it, "tau": tau, "inliers_mean": float(np.mean(mean)),
                        "inliers_std": float(np.mean(sd)), "inliers_variance": float(np.mean(var)),
                        f"inliers@{common}px_mean": float(np.nanmean(mc)), f"inliers@{common}px_std": float(np.nanmean(sdc)),
                        "checkpoint_err_mean_px": mean_or_none(ce), "checkpoint_err_std_px": mean_or_none(ces),
                        "failed_runs": fails})
    o = ctx.out
    cols = ["iterations", "tau", "inliers_mean", "inliers_std", "inliers_variance", f"inliers@{common}px_mean",
            f"inliers@{common}px_std", "checkpoint_err_mean_px", "checkpoint_err_std_px", "failed_runs"]
    o.save_table("table_conditions", agg, cols,
                 title=f"RANSAC settings, {len(seeds)} runs each (seeds {seeds[0]}..{seeds[-1]}), mean over {len(pairs)} pairs")
    o.save_raw("raw_runs.csv", rows)
    M = [[next(a["inliers_mean"] for a in agg if a["iterations"] == it and a["tau"] == t) for t in taus] for it in iters_list]
    S = [[next(a["inliers_std"] for a in agg if a["iterations"] == it and a["tau"] == t) for t in taus] for it in iters_list]
    rl, cl = [f"{it} it" for it in iters_list], [f"tau {t:g}" for t in taus]
    o.add_figure(plots.heatmap(M, rl, cl, "Mean inliers (own tau)", o.path("fig_inliers_mean.png"), "{:.0f}", ctx.banner,
                               "inliers"), "mean inliers")
    o.add_figure(plots.heatmap(S, rl, cl, "Std of inliers over runs", o.path("fig_inliers_std.png"), "{:.1f}",
                               ctx.banner, "std"), "std over runs")
    o.add_figure(plots.line_plot(iters_list, {f"tau {t:g}": [next(a["inliers_std"] for a in agg if a["iterations"] == it
                                                                  and a["tau"] == t) for it in iters_list] for t in taus},
                                 "Run-to-run spread vs iterations", "iterations", "std of inliers",
                                 o.path("fig_std_vs_iterations.png"), ctx.banner), "spread vs iterations")
    # degenerate-sample check on/off (a part not covered in class): same seeds, pipeline iterations and tau
    dg_rows = []
    for chk in (True, False):
        for key, src, dst in pairs:
            for sd in seeds:
                r = ransac_homography(src, dst, rc["iterations"], rc["tau"], refit, norm, sd, check_degenerate=chk)
                row = {"degenerate_check": chk, "pair": key, "seed": sd, "inliers": r["n_inliers"],
                       "degenerate_samples_drawn": r["n_degenerate"], "status": r["status"]}
                if have_cp and key in cp and r["H"] is not None:
                    row["checkpoint_err_px"] = float(np.mean(cpmod.errors(r["H"], cp[key])))
                dg_rows.append(row)
    dg_agg = []
    for chk in (True, False):
        rr = [r for r in dg_rows if r["degenerate_check"] == chk]
        dg_agg.append({"degenerate_check": "on" if chk else "off",
                       "degenerate_samples_per_run": mean_or_none([r["degenerate_samples_drawn"] for r in rr]),
                       "inliers_mean": mean_or_none([r["inliers"] for r in rr]),
                       "inliers_std": float(np.mean([np.std([r["inliers"] for r in rr if r["pair"] == k], ddof=1)
                                                     for k, _, _ in pairs])),
                       "checkpoint_err_mean_px": mean_or_none([r.get("checkpoint_err_px") for r in rr]),
                       "failed_runs": sum(r["status"] != "ok" for r in rr)})
    o.save_table("table_degenerate_check", dg_agg, ["degenerate_check", "degenerate_samples_per_run", "inliers_mean",
                                                    "inliers_std", "checkpoint_err_mean_px", "failed_runs"],
                 title=f"Degenerate-sample check on/off ({rc['iterations']} iterations, tau {rc['tau']} px, same seeds)")
    o.save_raw("raw_degenerate_check.csv", dg_rows)
    o.write_notes([f"refit {refit}, normalize {norm}, ratio {ratio}; inliers@{common}px makes tau settings comparable",
                   "check-point error: " + ("included" if have_cp else "NOT computed (check points missing)")],
                  ["Prediction (from logs/predictions.md)",
                   "Why does the spread shrink (or not) with more iterations?",
                   "What does a larger tau buy and cost? Compare own-tau inliers with inliers at the common tau."])
