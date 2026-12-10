#!/usr/bin/env python3
"""Compare outputs of the SYNTHETIC workspace with the known ground truth (code verification only).

    python tools/verify_synthetic_ground_truth.py [--root synthetic_workspace]

Checks
  * baseline pairwise homographies vs the true ones (mean/max error over each pair's overlap)
  * E7: estimated chains (frame L -> 0) vs the true chain, and the annotation-based reference chain
    vs the true chain, with the same last-frame error measure E7 uses
Writes <root>/results/ground_truth_check.json. Not applicable to real data (no ground truth there).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                            # noqa: E402

from src import synthetic, checkpoints as cpmod              # noqa: E402
from src.chaining import chain_between                       # noqa: E402
from src.config import Workspace                             # noqa: E402
from src.homography import project                           # noqa: E402
from src.reporting import save_json                          # noqa: E402


def saved_S(summary):
    W, H = summary["resolution"]
    sv = summary["saved"][0]
    sx, sy = sv["width"] / W, sv["height"] / H
    return np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]]), sv["width"], sv["height"]


def true_H(gt, S, a, b):
    K = np.array(gt["K"])
    Ra, Rb = np.array(gt["R"][str(a)]), np.array(gt["R"][str(b)])
    return S @ synthetic.gt_homography(K, Ra, Rb) @ np.linalg.inv(S)


def last_err(M, w, h):
    gx, gy = np.meshgrid(np.linspace(0.1, 0.9, 5) * (w - 1), np.linspace(0.1, 0.9, 5) * (h - 1))
    P = np.c_[gx.ravel(), gy.ravel()]
    return float(np.nanmean(np.linalg.norm(project(M, P) - P, axis=1)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "synthetic_workspace"))
    a = ap.parse_args(argv)
    ws = Workspace(a.root)
    if not ws.synthetic:
        print("not a synthetic workspace - there is no ground truth for real data")
        return 1
    gt = json.loads((ws.root / "ground_truth" / "set1.json").read_text())
    out = {"WARNING": "synthetic ground-truth check, code verification only"}
    # baseline pairwise H
    summ = json.loads((ws.frames_dir("set1_default") / "summary.json").read_text())
    S, w, h = saved_S(summ)
    src = [s["src_frame"] for s in summ["saved"]]
    pb = ws.results / "baseline" / "pairwise_H.json"
    if pb.exists():
        rows = []
        ys, xs = np.mgrid[0:h:16, 0:w:16]
        grid = np.c_[xs.ravel(), ys.ravel()].astype(float)
        for i, p in enumerate(json.loads(pb.read_text())["pairs"]):
            Ht = true_H(gt, S, src[i], src[i + 1])
            q = project(Ht, grid)
            ov = (q[:, 0] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] >= 0) & (q[:, 1] <= h - 1)
            e = np.linalg.norm(project(np.array(p["H"]), grid[ov]) - q[ov], axis=1)
            rows.append({"pair": p["pair"], "mean_px": float(e.mean()), "max_px": float(e.max())})
        out["baseline_pairwise_vs_truth"] = rows
        print("baseline pairwise H vs truth (over the overlap):")
        for r in rows:
            print(f"  {r['pair']}: mean {r['mean_px']:.3f} px, max {r['max_px']:.3f} px")
    # E7
    pe = ws.results / "E7" / "raw_summary.json"
    if pe.exists():
        raw = json.loads(pe.read_text())
        L = raw["common_last_src_frame"]
        s60 = json.loads((ws.frames_dir("set1_every60") / "summary.json").read_text())
        S6, w6, h6 = saved_S(s60)
        H_true = true_H(gt, S6, L, 0)
        rows = []
        for N, H in raw["H_est_last_to_first"].items():
            if H is None:
                continue
            rows.append({"interval": int(N), "est_vs_truth_last_px": last_err(np.linalg.inv(H_true) @ np.array(H), w6, h6)})
        cp = cpmod.load(ws.checkpoint_file("set1_every60"))
        K = len(s60["saved"]) - 1
        Hm = [cpmod.manual_homography(cp[cpmod.pair_key(k)])[0] for k in range(K)]
        H_ref = chain_between(Hm, K, 0)
        ref_err = last_err(np.linalg.inv(H_true) @ H_ref, w6, h6)
        out["E7"] = {"common_last_src_frame": L, "estimated_chains": rows,
                     "annotation_reference_vs_truth_last_px": ref_err,
                     "reported_by_E7": [{k: s.get(k) for k in ("interval", "acc_err_last_px_grid",
                                                               "ref_uncertainty_last_px_median")} for s in raw["summary"]]}
        print("E7 chained frame L -> 0, error at the last frame (5x5 grid, px):")
        for r in rows:
            print(f"  every {r['interval']:2d}: estimated chain vs truth {r['est_vs_truth_last_px']:.2f}")
        print(f"  annotation-based reference chain vs truth: {ref_err:.2f}")
    save_json(ws.results / "ground_truth_check.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
