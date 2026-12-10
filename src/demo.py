"""--synthetic-demo: run the whole NumPy pipeline on synthetic frames with a known answer.

Outputs go to results/synthetic_demo/ and are stamped SYNTHETIC: they verify the implementation and
are not results of the assignment.
"""
import time

import numpy as np

from . import synthetic, homography, warping, plots
from .blending import luminance
from .config import load_pipeline_config
from .imgproc import downscale_for_preview
from .pipeline import feature_settings, extract_features, pairwise_homographies, stitch, write_rgb
from .reporting import save_json, environment_info, md_table, SYNTHETIC_BANNER


def run_demo(ws, n_frames=3, step_deg=15.0, size=(1280, 720), seed=0, log=print):
    cfg = load_pipeline_config()
    out = ws.result_dir("synthetic_demo")
    t0 = time.time()
    seq = synthetic.rotation_sequence(n_frames, step_deg, size[0], size[1], 70.0, seed=seed, jitter_deg=0.3)
    frames = seq["frames"]
    for i, f in enumerate(frames):
        write_rgb(out / f"input_frame_{i:03d}.png", f)
    s = feature_settings(cfg)
    feats = {}
    rows = []
    for i, f in enumerate(frames):
        t = time.time()
        feats[i] = extract_features(luminance(f), s)
        rows.append({"frame": i, "keypoints": len(feats[i][0]), "time_s": round(time.time() - t, 3)})
    res = pairwise_homographies(feats, n_frames, cfg)
    ys, xs = np.mgrid[0:size[1]:20, 0:size[0]:20]
    grid = np.c_[xs.ravel(), ys.ravel()].astype(float)
    pair_rows = []
    for i, r in enumerate(res):
        Hgt = seq["H_pairwise"][i]
        q = homography.project(Hgt, grid)
        ov = (q[:, 0] >= 0) & (q[:, 0] <= size[0] - 1) & (q[:, 1] >= 0) & (q[:, 1] <= size[1] - 1)
        e = np.linalg.norm(homography.project(r["H"], grid[ov]) - q[ov], axis=1) if r["H"] is not None else np.array([np.nan])
        pair_rows.append({"pair": f"{i}-{i + 1}", "matches": r["n_matches"], "inliers": r["n_inliers"],
                          "H_error_vs_truth_mean_px": float(np.mean(e)), "H_error_vs_truth_max_px": float(np.max(e))})
        plots.matches_figure(luminance(frames[i]), luminance(frames[i + 1]), r["src"], r["dst"], r["inliers"],
                             out / f"matches_{i}-{i + 1}.png", f"pair {i}-{i + 1}: RANSAC inliers green, outliers red",
                             SYNTHETIC_BANNER)
    st = stitch(frames, [r["H"] for r in res], cfg)
    write_rgb(out / "panorama.png", st["panorama"])
    write_rgb(out / "panorama_preview.jpg", downscale_for_preview(st["panorama"], 2400))
    st_gt = stitch(frames, seq["H_pairwise"], cfg)
    write_rgb(out / "panorama_with_true_H.jpg", downscale_for_preview(st_gt["panorama"], 2400))
    # parallax pair (Set 2 analogue)
    par = synthetic.parallax_sequence(2, 0.4, size[0], size[1], seed=seed)
    pf = {i: extract_features(luminance(f), s) for i, f in enumerate(par["frames"])}
    pr = pairwise_homographies(pf, 2, cfg)[0]
    near = par["near_masks"][0]
    xy = np.round(pr["src"]).astype(int)
    on = near[xy[:, 1], xy[:, 0]] if len(xy) else np.zeros(0, bool)
    par_row = {"matches": pr["n_matches"], "inliers": pr["n_inliers"],
               "inlier_rate_near_board": float(pr["inliers"][on].mean()) if on.any() else None,
               "inlier_rate_background": float(pr["inliers"][~on].mean()) if (~on).any() else None}
    plots.matches_figure(luminance(par["frames"][0]), luminance(par["frames"][1]), pr["src"], pr["dst"], pr["inliers"],
                         out / "parallax_matches.png", "parallax pair: one homography fits one depth layer only",
                         SYNTHETIC_BANNER)
    stats = {"WARNING": SYNTHETIC_BANNER, "config": cfg, "seed": seed, "n_frames": n_frames, "step_deg": step_deg,
             "size": size, "features": rows, "pairs": pair_rows, "parallax_pair": par_row,
             "panorama": {"shape": list(st["panorama"].shape), "reference": st["reference"],
                          "finite": bool(np.all(np.isfinite(st["panorama"]))),
                          "canvas_clipped": st["canvas"]["clipped"]},
             "true_H_pairwise": [H.tolist() for H in seq["H_pairwise"]],
             "estimated_H_pairwise": [None if r["H"] is None else r["H"].tolist() for r in res],
             "environment": environment_info(), "seconds": round(time.time() - t0, 2)}
    save_json(out / "demo_stats.json", stats)
    text = (f"# Synthetic demo\n\n> **{SYNTHETIC_BANNER}**\n\n"
            f"Frames: {n_frames} synthetic views of a camera panning {step_deg} deg per frame (known homographies).\n\n"
            + md_table(pair_rows, list(pair_rows[0].keys())) + "\n\nParallax pair: " + str(par_row) + "\n")
    (out / "README.md").write_text(text, encoding="utf-8")
    log(text)
    log(f"outputs: {out}")
    return stats
