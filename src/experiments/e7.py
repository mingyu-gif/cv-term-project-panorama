"""E7 Frame interval: every 5 / 15 / 30 / 60 frames - inliers per pair, accumulated error at the
last frame.

Common span: all four extractions start at video frame 0, and every multiple of 60 belongs to all of
them (anchors). Each sequence is cut at the common last frame L = the last anchor (the last frame of
set1_every60), so all intervals cover the same physical sweep 0..L.

Accumulated error at the last frame (an annotation-based ESTIMATE, not ground truth):
  H_est = chained pipeline homographies of the interval, frame L -> frame 0
  H_ref = chained reference homographies, each fitted to the 5 hand-marked check points of one
          anchor pair in data/checkpoints/set1_every60.json, frame L -> frame 0
  for fixed points p of frame L (the hand-marked points of the last anchor pair that lie in L, and
  a 5x5 grid):
      err_last_px = || pi(H_ref^-1 H_est p) - p ||   (pixels of the last frame)
(Distances in frame 0's coordinates are not used: for a 60-80 degree sweep the last frame lies
partly behind frame 0's image plane, where they are undefined or hugely magnified.)
The reference chain also accumulates annotation error. Its uncertainty at the last frame is
estimated by a bootstrap: the hand-marked points are perturbed with Gaussian click noise
(`click_noise_px`, default 1 px), the reference chain is rebuilt `bootstrap` times and the same
error is measured against the unperturbed reference (median and 90th percentile). Differences
between intervals smaller than this are not resolved by the annotation.
Without the anchor check points the error is not computed.
"""
import numpy as np

from .. import checkpoints as cpmod, plots
from ..chaining import chain_between
from ..homography import project
from .common import MissingData, pipeline_homographies, frames_todo


def run(ctx):
    e = ctx.ecfg
    intervals = e.get("intervals", [5, 15, 30, 60])
    anchor_name = e.get("anchor_set", "set1_every60")
    sets, missing = {}, []
    for N in intervals:
        try:
            sets[N] = ctx.frameset(f"set1_every{N}")
        except MissingData:
            missing.append(f"set1_every{N}")
    if missing:
        raise MissingData([f"data/frames/{m}/ missing" for m in missing], [frames_todo(missing[0])])
    for N, fs in sets.items():
        if fs.src_frames() is None or None in fs.src_frames():
            raise MissingData([f"{fs.dir}/summary.json missing or incomplete (needed for frame indices)"],
                              [frames_todo(f"set1_every{N}")])
    anchors_fs = sets.get(60) or ctx.frameset(anchor_name)
    anchor_src = anchors_fs.src_frames()
    L = anchor_src[-1]
    rows_pairs, summary, chains = [], [], {}
    for N in intervals:
        fs = sets[N]
        src = fs.src_frames()
        if 60 % N:
            ctx.log(f"    warning: interval {N} does not divide 60; the common last frame may differ")
        keep = [i for i, s in enumerate(src) if s <= L]
        last_idx = keep[-1]
        res, Hp, _ = pipeline_homographies(ctx, fs)
        Hp, res = Hp[:last_idx], res[:last_idx]
        inl = []
        for i, r in enumerate(res):
            rows_pairs.append({"interval": N, "pair": f"{i}-{i + 1}", "src_frames": f"{src[i]}-{src[i + 1]}",
                               "matches": r["n_matches"], "inliers": r["n_inliers"], "status": r["status"]})
            inl.append(r["n_inliers"])
        ok = all(H is not None for H in Hp)
        H_est = chain_between(Hp, last_idx, 0) if ok else None
        chains[N] = H_est
        summary.append({"interval": N, "frames_used": last_idx + 1, "pairs": len(Hp),
                        "src_first": src[0], "src_last": src[last_idx],
                        "common_last_matches": src[last_idx] == L,
                        "inliers_mean": float(np.mean(inl)) if inl else None,
                        "inliers_min": int(np.min(inl)) if inl else None,
                        "inliers_max": int(np.max(inl)) if inl else None,
                        "failed_pairs": sum(r["status"] != "ok" for r in res),
                        "chain_path": f"frames 0..{last_idx} of set1_every{N} (src 0..{src[last_idx]}) -> frame 0"})
    # accumulated error vs annotation-based reference chain
    cp, issues = ctx.checkpoints(anchor_name, anchors_fs)
    have = cp is not None and not issues
    ref_info = []
    if have:
        K = len(anchors_fs) - 1
        Hm = []
        for k in range(K):
            H, info = cpmod.manual_homography(cp[cpmod.pair_key(k)])
            Hm.append(H)
            ref_info.append({"anchor_pair": cpmod.pair_key(k), "points": info["n_points"],
                             "fit_residual_mean_px": info.get("fit_residual_mean_px"),
                             "fit_residual_max_px": info.get("fit_residual_max_px"),
                             "loo_median_px": info.get("loo_median_px")})
        H_ref = chain_between(Hm, K, 0) if all(H is not None for H in Hm) else None
        w, h = anchors_fs.size(K)
        pts_cp = cp[cpmod.pair_key(K - 1)][:, 2:4]                    # marked points lying in frame L
        gx, gy = np.meshgrid(np.linspace(0.1, 0.9, 5) * (w - 1), np.linspace(0.1, 0.9, 5) * (h - 1))
        pts_grid = np.c_[gx.ravel(), gy.ravel()]
        for s in summary:
            H_est = chains[s["interval"]]
            if H_est is None or H_ref is None or not s["common_last_matches"]:
                s["acc_err_last_px_checkpoints"] = None
                continue
            M = np.linalg.inv(H_ref) @ H_est
            for nm, P in (("checkpoints", pts_cp), ("grid", pts_grid)):
                s[f"acc_err_last_px_{nm}"] = float(np.nanmean(np.linalg.norm(project(M, P) - P, axis=1)))
        # bootstrap uncertainty of the annotation-based reference at the last frame
        if H_ref is not None:
            rng = np.random.default_rng(e.get("bootstrap_seed", 0))
            sig = e.get("click_noise_px", 1.0)
            errs = []
            for _ in range(e.get("bootstrap", 200)):
                Hb = []
                for k in range(K):
                    pts = cp[cpmod.pair_key(k)]
                    Hk, _ = cpmod.manual_homography(pts + rng.normal(0, sig, pts.shape))
                    Hb.append(Hk)
                if any(H is None for H in Hb):
                    continue
                Mb = np.linalg.inv(chain_between(Hb, K, 0)) @ H_ref
                errs.append(float(np.nanmean(np.linalg.norm(project(Mb, pts_grid) - pts_grid, axis=1))))
            if errs:
                ref_unc = {"click_noise_px": sig, "bootstrap": len(errs),
                           "ref_uncertainty_last_px_median": float(np.median(errs)),
                           "ref_uncertainty_last_px_p90": float(np.percentile(errs, 90))}
                for s in summary:
                    s.update({k: v for k, v in ref_unc.items() if k.startswith("ref_")})
    else:
        ctx.defer("requires_manual_annotation",
                  f"accumulated error needs data/checkpoints/{anchor_name}.json (anchor pairs)"
                  + (f" ({issues[:3]})" if cp is not None else ""),
                  f"python main.py --annotate --frames {anchor_name}")
        for s in summary:
            s["acc_err_last_px_checkpoints"] = "requires_manual_annotation"
    o = ctx.out
    cols = ["interval", "frames_used", "pairs", "src_last", "common_last_matches", "inliers_mean", "inliers_min",
            "inliers_max", "failed_pairs", "acc_err_last_px_checkpoints", "acc_err_last_px_grid",
            "ref_uncertainty_last_px_median", "ref_uncertainty_last_px_p90"]
    o.save_table("table_intervals", summary, cols,
                 title=f"Frame intervals over the common span src 0..{L} (accumulated error: annotation-based estimate)")
    o.save_table("table_pairs", rows_pairs, ["interval", "pair", "src_frames", "matches", "inliers", "status"],
                 title="Inliers per pair")
    if ref_info:
        o.save_table("table_reference_chain", ref_info, ["anchor_pair", "points", "fit_residual_mean_px",
                                                          "fit_residual_max_px"],
                     title="Accuracy of the annotation-based reference homographies (anchor pairs)")
    o.save_raw("raw_summary.json", {"common_last_src_frame": L, "anchors": anchor_src, "summary": summary,
                                    "pairs": rows_pairs, "reference_chain": ref_info,
                                    "H_est_last_to_first": {N: (None if H is None else H.tolist()) for N, H in chains.items()}})
    ser = {}
    for N in intervals:
        pr = [r for r in rows_pairs if r["interval"] == N]
        xs = [int(r["src_frames"].split("-")[0]) for r in pr]
        ser[f"every {N}"] = (xs, [r["inliers"] for r in pr])
    o.add_figure(plots.line_plot(None, ser, "Inliers per pair along the sweep", "source frame of the pair start",
                                 "RANSAC inliers", o.path("fig_inliers_per_pair.png"), ctx.banner),
                 "inliers per pair vs position")
    o.add_figure(plots.grouped_bar([f"every {s['interval']}" for s in summary],
                                   {"mean inliers per pair": [s["inliers_mean"] for s in summary]},
                                   "Mean inliers per pair", "inliers", o.path("fig_inliers_mean.png"), ctx.banner,
                                   annotate=True), "mean inliers")
    if have:
        o.add_figure(plots.grouped_bar([f"every {s['interval']}" for s in summary],
                                       {"check points of the last frame": [s.get("acc_err_last_px_checkpoints") for s in summary],
                                        "5x5 grid of the last frame": [s.get("acc_err_last_px_grid") for s in summary]},
                                       "Accumulated error at the last frame (vs annotation-based chain)",
                                       "px in the last frame", o.path("fig_accumulated_error.png"), ctx.banner),
                     "accumulated error (estimate)")
    o.write_notes([f"common span: source frames 0..{L} (last anchor of {anchor_name})",
                   "accumulated error: " + ("computed against the annotation-based reference chain" if have
                                            else "requires_manual_annotation (not computed)")],
                  ["Prediction (from logs/predictions.md)",
                   "How do overlap (interval) and the number of chained homographies trade off?",
                   "How large is the reference chain's own uncertainty compared with the measured differences?"])
