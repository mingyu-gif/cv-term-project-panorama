"""E1a Detector: own Harris (fixed scale) vs own SIFT detector, both with the own SIFT descriptor
and the same matcher.

Pairs
  * one frame vs its copies downscaled 1.5x / 2x / 3x (test_pairs.downscaled_copy): exact truth,
    scored with test_pairs.correct_matches (tol 2 px in the copy)
  * adjacent frames of set1_default: NO exact truth. Two separately labelled measures:
      approx_correct@tol - matches within tol px of the reference homography fitted to the five
                           hand-marked check points of that pair (approximate truth; its own
                           accuracy is reported as the leave-one-out error of the check points)
      ransac_inliers     - matches consistent with the RANSAC model (NOT ground truth)
"""
import numpy as np

import test_pairs
from .. import checkpoints as cpmod, homography, plots
from ..matching import match_descriptors
from ..pipeline import feature_settings, extract_features
from ..reporting import file_hash
from .common import precision, resolve_index, mean_or_none

DETECTORS = ("harris", "sift")


def _copy_features(ctx, fs, idx, settings, kind, arg, copy):
    key = f"{file_hash(fs.files[idx])}:{kind}{arg}"
    return ctx.cache.get(copy.astype(np.float32) / 255.0, settings, key)


def _cfg_for(ctx, max_kp=None):
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in ctx.cfg.items()}
    imp = ctx.ecfg.get("descriptor_improvements", "pipeline")
    if imp != "pipeline":
        cfg["sift"]["improvements"] = list(imp)
    if max_kp:
        cfg["sift"]["max_keypoints"] = max_kp
        cfg["harris"]["max_keypoints"] = max_kp
    return cfg


def evaluate(ctx, fs, cfg, cp, label):
    e = ctx.ecfg
    ratio = e.get("ratio", ctx.cfg["matching"]["ratio"])
    tol = e.get("tol_copies", 2.0)
    tols = e.get("adjacent_tolerances_px", [2, 5, 10])
    n = len(fs)
    ci = resolve_index(e.get("copy_frame", "middle"), n)
    g8 = fs.gray_u8(ci)
    copy_rows, adj_rows, vis = [], [], {}
    for det in DETECTORS:
        s = feature_settings(cfg, det)
        feats = ctx.features(fs, det, cfg)
        ka, da = feats[ci]
        for f in e.get("factors", list(test_pairs.FACTORS)):
            small, T = test_pairs.downscaled_copy(g8, f)
            kb, db = _copy_features(ctx, fs, ci, s, "down", f, small)
            m = match_descriptors(da, db, ratio)
            ok = test_pairs.correct_matches(ka.xy, kb.xy, m, T, tol)
            copy_rows.append({"variant": label, "detector": det, "pair": f"frame {ci} vs {f}x down",
                              "factor": f, "kp_original": len(ka), "kp_copy": len(kb), "matches": len(m),
                              "correct": int(ok.sum()), "precision": precision(ok)})
            if f == 2.0:
                vis[det] = (small, ka.xy[m[:, 0]] if len(m) else np.zeros((0, 2)),
                            kb.xy[m[:, 1]] if len(m) else np.zeros((0, 2)), ok)
        for i in range(n - 1):
            (k1, d1), (k2, d2) = feats[i], feats[i + 1]
            m = match_descriptors(d1, d2, ratio)
            src, dst = k1.xy[m[:, 0]], k2.xy[m[:, 1]]
            r = homography.ransac_homography(src, dst, ctx.cfg["ransac"]["iterations"], ctx.cfg["ransac"]["tau"],
                                             ctx.cfg["ransac"]["refit"], ctx.cfg["ransac"]["normalize"],
                                             ctx.cfg["ransac"]["seed"])
            row = {"variant": label, "detector": det, "pair": f"{i}-{i + 1}", "kp_a": len(k1), "kp_b": len(k2),
                   "matches": len(m), "ransac_inliers_NOT_GT": r["n_inliers"]}
            key = cpmod.pair_key(i)
            if cp is not None and key in cp and len(cp[key]) >= 4:
                Hm, info = cpmod.manual_homography(cp[key])
                row["ref_H_fit_residual_px"] = info.get("fit_residual_mean_px")
                row["ref_H_loo_median_px"] = info.get("loo_median_px")
                if Hm is not None and r["n_inliers"]:
                    # how far the point-only reference H is from the dense RANSAC inliers (its own accuracy)
                    e_ref = homography.reprojection_errors(Hm, src[r["inliers"]], dst[r["inliers"]])
                    row["ref_H_vs_ransac_inliers_median_px"] = float(np.median(e_ref))
                if Hm is not None and len(m):
                    err = homography.reprojection_errors(Hm, src, dst)
                    for t in tols:
                        okt = err < t
                        row[f"approx_correct@{t}px"] = int(okt.sum())
                        row[f"approx_precision@{t}px"] = precision(okt)
            adj_rows.append(row)
    return copy_rows, adj_rows, vis, ci


def run(ctx):
    e = ctx.ecfg
    fs = ctx.frameset("set1_default")
    cp, issues = ctx.checkpoints("set1_default", fs)
    if cp is None or issues:
        ctx.defer("requires_manual_annotation",
                  "adjacent-pair correctness needs data/checkpoints/set1_default.json"
                  + (f" ({len(issues)} issue(s): {issues[:3]})" if cp is not None else ""),
                  "python main.py --annotate --frames set1_default")
    cfg = _cfg_for(ctx)
    copy_rows, adj_rows, vis, ci = evaluate(ctx, fs, cfg, cp, "natural")
    tols = e.get("adjacent_tolerances_px", [2, 5, 10])
    prim = e.get("adjacent_primary_tol_px", 5)

    # secondary: equal key-point budgets (strongest N of each detector)
    eq_rows_c, eq_rows_a = [], []
    if e.get("equalize_keypoints", True):
        counts = {d: np.median([r["kp_a"] for r in adj_rows if r["detector"] == d] or [0]) for d in DETECTORS}
        N = int(min(counts.values()))
        if N > 10:
            eq_rows_c, eq_rows_a, _, _ = evaluate(ctx, fs, _cfg_for(ctx, N), cp, f"top{N}")

    o = ctx.out
    cols_c = ["variant", "detector", "pair", "kp_original", "kp_copy", "matches", "correct", "precision"]
    o.save_table("table_copies", copy_rows + eq_rows_c, cols_c,
                 title="Original vs downscaled copies (exact truth, test_pairs.correct_matches, tol 2 px)")
    cols_a = ["variant", "detector", "pair", "kp_a", "kp_b", "matches", "ransac_inliers_NOT_GT",
              "ref_H_fit_residual_px", "ref_H_vs_ransac_inliers_median_px"] + [f"approx_correct@{t}px" for t in tols] + [f"approx_precision@{prim}px"]
    o.save_table("table_adjacent", adj_rows + eq_rows_a, cols_a,
                 title="Adjacent frames (approximate truth from hand-marked check points; RANSAC inliers are not truth)")
    o.save_raw("raw_copies.csv", copy_rows + eq_rows_c)
    o.save_raw("raw_adjacent.csv", adj_rows + eq_rows_a)

    facs = e.get("factors", list(test_pairs.FACTORS))
    ser = {d: [next(r["correct"] for r in copy_rows if r["detector"] == d and r["factor"] == f) for f in facs]
           for d in DETECTORS}
    o.add_figure(plots.grouped_bar([f"{f}x" for f in facs], ser, "Correct matches, original vs downscaled copy",
                                   "correct matches", o.path("fig_copies_correct.png"), ctx.banner, annotate=True),
                 "correct matches per downscale factor")
    serp = {d: [next(r["precision"] for r in copy_rows if r["detector"] == d and r["factor"] == f) for f in facs]
            for d in DETECTORS}
    o.add_figure(plots.grouped_bar([f"{f}x" for f in facs], serp, "Precision, original vs downscaled copy",
                                   "precision", o.path("fig_copies_precision.png"), ctx.banner, ylim=(0, 1.05)),
                 "precision per downscale factor")
    pairs = [r["pair"] for r in adj_rows if r["detector"] == "sift"]
    key = f"approx_correct@{prim}px" if cp is not None and not issues else "ransac_inliers_NOT_GT"
    sera = {d: [r.get(key) for r in adj_rows if r["detector"] == d] for d in DETECTORS}
    ylab = (f"matches within {prim} px of check-point H (approx.)" if key.startswith("approx")
            else "RANSAC inliers (NOT ground truth)")
    o.add_figure(plots.grouped_bar(pairs, sera, "Adjacent frames", ylab, o.path("fig_adjacent.png"), ctx.banner),
                 f"adjacent pairs: {ylab}")
    g = fs.gray(ci)
    for d, (small, xa, xb, ok) in vis.items():
        o.add_figure(plots.matches_figure(g, small.astype(np.float32) / 255.0, xa, xb, ok,
                                          o.path(f"fig_matches_{d}_2x.png"),
                                          f"{d}: frame {ci} vs 2x downscaled copy - correct (green) / wrong (red)",
                                          ctx.banner), f"{d} matches on the 2x copy")

    measured = [f"copy frame index {ci} ({fs.name(ci)}), ratio {e.get('ratio', ctx.cfg['matching']['ratio'])}, "
                f"descriptor improvements: {cfg['sift']['improvements'] or 'none (lecture baseline)'}"]
    for d in DETECTORS:
        tot = sum(r["correct"] for r in copy_rows if r["detector"] == d)
        measured.append(f"{d}: total correct matches over the downscaled copies = {tot}; mean precision = "
                        f"{mean_or_none([r['precision'] for r in copy_rows if r['detector'] == d])}")
    if cp is None or issues:
        measured.append("adjacent-pair approximate correctness NOT computed: check points missing or invalid")
    o.write_notes(measured, [
        "Prediction (copied from logs/predictions.md, written before running)",
        "Why does the fixed-scale Harris detector behave as it does on the downscaled copies?",
        "How do the adjacent-frame results compare with the copies, and how reliable is the check-point reference (LOO error)?",
        "Does equalising the key-point budget change the conclusion?"])
