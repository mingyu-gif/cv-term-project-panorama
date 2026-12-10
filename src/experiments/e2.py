"""E2 Ratio test: off / 0.6 / 0.75 / 0.9 - number of matches, inlier ratio, RANSAC iterations needed.

For every adjacent pair of set1_default and every ratio setting:
  matches        number of matches kept by the ratio test ("off" = plain nearest neighbour)
  inliers        inliers of the RANSAC model (pipeline tau, `estimation_iterations` iterations so the
                 estimate of the inlier ratio is stable, fixed seed)
  w              inliers / matches (estimated inlier ratio)
  N_needed(p)    ceil(log(1 - p) / log(1 - w^4)), the THEORETICAL number of iterations for
                 probability p of drawing at least one all-inlier sample (inf if w = 0, 1 if w = 1)
  iters_to_95    EMPIRICAL: first iteration at which the best-so-far 4-point model reached 95 % of
                 the inlier count it ends with (`empirical_fraction`), median over `seeds` runs of
                 `estimation_iterations` iterations. (The iteration of the final winner itself is
                 not used: with many near-equivalent good samples it is uniformly spread.)
The theoretical N is not the number of iterations actually run.
"""
import numpy as np

from .. import plots
from ..homography import ransac_homography, required_iterations
from ..matching import match_descriptors
from .common import mean_or_none


def run(ctx):
    e = ctx.ecfg
    fs = ctx.frameset("set1_default")
    feats = ctx.features(fs)
    ratios = e.get("ratios", ["off", 0.6, 0.75, 0.9])
    ps = e.get("p", [0.99])
    iters = e.get("estimation_iterations", 2000)
    seeds = list(range(e.get("seeds", 10)))
    rc = ctx.cfg["ransac"]
    rows = []
    for rat in ratios:
        for i in range(len(fs) - 1):
            (ka, da), (kb, db) = feats[i], feats[i + 1]
            m = match_descriptors(da, db, rat)
            src, dst = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
            best_iters, inl = [], []
            frac = e.get("empirical_fraction", 0.95)
            for s in seeds:
                r = ransac_homography(src, dst, iters, rc["tau"], rc["refit"], rc["normalize"], s, keep_trace=True)
                inl.append(r["n_inliers"])
                if r["best_iter"] is not None and r["n_inliers_sample"] > 0:
                    target = np.ceil(frac * r["n_inliers_sample"])
                    best_iters.append(int(np.argmax(r["trace"] >= target)) + 1)
            n_in = int(np.median(inl)) if inl else 0
            w = n_in / len(m) if len(m) else 0.0
            row = {"ratio": str(rat), "pair": f"{i}-{i + 1}", "matches": len(m), "inliers": n_in,
                   "inlier_ratio": w if len(m) else None,
                   "empirical_iters_to_95_median": float(np.median(best_iters)) if best_iters else None,
                   "empirical_iters_to_95_max": int(max(best_iters)) if best_iters else None}
            for p in ps:
                row[f"N_needed_p{p}"] = required_iterations(w, p) if len(m) >= 4 else None
            rows.append(row)
    agg = []
    for rat in ratios:
        rr = [r for r in rows if r["ratio"] == str(rat)]
        a = {"ratio": str(rat), "pairs": len(rr), "matches_mean": mean_or_none([r["matches"] for r in rr]),
             "inliers_mean": mean_or_none([r["inliers"] for r in rr]),
             "inlier_ratio_mean": mean_or_none([r["inlier_ratio"] for r in rr]),
             "inlier_ratio_min": min([r["inlier_ratio"] for r in rr if r["inlier_ratio"] is not None], default=None),
             "empirical_iters_to_95_median": mean_or_none([r["empirical_iters_to_95_median"] for r in rr])}
        for p in ps:
            vals = [r[f"N_needed_p{p}"] for r in rr if r[f"N_needed_p{p}"] is not None]
            a[f"N_needed_p{p}_median"] = float(np.median(vals)) if vals else None
            a[f"N_needed_p{p}_worst_pair"] = max(vals) if vals else None
        agg.append(a)
    o = ctx.out
    p0 = ps[0]
    o.save_table("table_ratio", agg, ["ratio", "pairs", "matches_mean", "inliers_mean", "inlier_ratio_mean",
                                      "inlier_ratio_min", f"N_needed_p{p0}_median", f"N_needed_p{p0}_worst_pair",
                                      "empirical_iters_to_95_median"],
                 title=f"Ratio test settings (mean over adjacent pairs; N_needed = ceil(log(1-p)/log(1-w^4)), p={p0})")
    o.save_table("table_per_pair", rows, list(rows[0].keys()) if rows else [], title="Per pair")
    o.save_raw("raw_per_pair.csv", rows)
    cats = [a["ratio"] for a in agg]
    o.add_figure(plots.grouped_bar(cats, {"matches": [a["matches_mean"] for a in agg],
                                          "inliers": [a["inliers_mean"] for a in agg]},
                                   "Matches and RANSAC inliers per ratio setting", "count (mean over pairs)",
                                   o.path("fig_matches_inliers.png"), ctx.banner), "matches and inliers")
    o.add_figure(plots.grouped_bar(cats, {"inlier ratio": [a["inlier_ratio_mean"] for a in agg]},
                                   "Inlier ratio w", "w (mean over pairs)", o.path("fig_inlier_ratio.png"),
                                   ctx.banner, ylim=(0, 1.05), annotate=True), "inlier ratio")
    o.add_figure(plots.grouped_bar(cats, {f"theoretical N (p={p0}), median": [a[f"N_needed_p{p0}_median"] for a in agg],
                                          "empirical: iterations to 95 % of final inliers": [a["empirical_iters_to_95_median"] for a in agg]},
                                   "RANSAC iterations needed", "iterations (log scale)", o.path("fig_iterations.png"),
                                   ctx.banner, log=True), "theoretical vs empirical iterations")
    o.write_notes([f"{len(fs) - 1} adjacent pairs; RANSAC tau {rc['tau']} px, refit {rc['refit']}, normalize "
                   f"{rc['normalize']}, {iters} iterations x {len(seeds)} seeds per pair (inliers = median over seeds)",
                   "N_needed is computed from the estimated w, not measured; iters_to_95 is measured from the RANSAC trace"],
                  ["Prediction (from logs/predictions.md)",
                   "How does the ratio threshold trade the number of matches against their inlier ratio?",
                   "How do the theoretical and empirical iteration counts compare, and why?"])
