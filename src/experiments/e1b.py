"""E1b Improving SIFT.

Procedure (all on one frame of set1_default and its copies downscaled 1.5/2/3x and rotated
15/30/90 degrees, with the same matcher settings for every version):
  1. baseline = the descriptor/detector exactly as specified in the assignment (no improvement)
  2. candidates are added one at a time in the configured order; each step reports correct matches
     and precision before and after. A candidate is kept according to experiments/e1b.json:
     "keep" overrides (true/false per candidate) or the documented auto rule
  3. ablation: every kept improvement is removed from the final version, one at a time
  4. diagnostics (baseline and final): repeatability and orientation error of repeated key-points,
     to help identify the failure that motivates each improvement
The motivation of each improvement ("observed_failure") must be written by the student in
experiments/e1b.json after looking at the baseline diagnostics; it is never generated.
"""
import copy
import datetime

import numpy as np

import test_pairs
from .. import plots
from ..matching import match_descriptors
from ..pipeline import feature_settings
from ..reporting import file_hash, save_json
from ..sift_variants import IMPROVEMENTS, DEFAULT_ORDER, validate
from .common import precision, resolve_index


def _pairs(ctx, g8):
    e = ctx.ecfg
    out = []
    for f in e.get("factors", list(test_pairs.FACTORS)):
        img, T = test_pairs.downscaled_copy(g8, f)
        out.append((f"down{f}x", "down", f, img, T))
    for a in e.get("angles", list(test_pairs.ANGLES)):
        img, T = test_pairs.rotated_copy(g8, a)
        out.append((f"rot{a}", "rot", a, img, T))
    return out


def _features(ctx, image, imp, key):
    cfg = copy.deepcopy(ctx.cfg)
    cfg["sift"]["improvements"] = list(imp)
    s = feature_settings(cfg, "sift")
    return ctx.cache.get(image.astype(np.float32) / 255.0, s, key)


def evaluate(ctx, g8, base_key, pairs, imp):
    ratio = ctx.ecfg.get("ratio", ctx.cfg["matching"]["ratio"])
    tol = ctx.ecfg.get("tol", 2.0)
    ka, da = _features(ctx, g8, imp, base_key)
    per = []
    for name, kind, arg, img, T in pairs:
        kb, db = _features(ctx, img, imp, f"{base_key}:{name}")
        m = match_descriptors(da, db, ratio)
        ok = test_pairs.correct_matches(ka.xy, kb.xy, m, T, tol)
        per.append({"pair": name, "kp_a": len(ka), "kp_b": len(kb), "matches": len(m),
                    "correct": int(ok.sum()), "precision": precision(ok)})
    precs = [p["precision"] for p in per if p["precision"] is not None]
    return {"improvements": list(imp), "per_pair": per, "total_correct": int(sum(p["correct"] for p in per)),
            "mean_precision": float(np.mean(precs)) if precs else None, "kp_original": len(ka)}


def diagnostics(ctx, g8, base_key, pairs, imp, tol=2.0):
    """Repeatability and orientation error of spatially repeated key-points (exact T known)."""
    ka, _ = _features(ctx, g8, imp, base_key)
    rows, ori = [], {}
    for name, kind, arg, img, T in pairs:
        kb, _ = _features(ctx, img, imp, f"{base_key}:{name}")
        h, w = img.shape[:2]
        pa = np.c_[ka.xy, np.ones(len(ka))] @ T.T
        pa = pa[:, :2] / pa[:, 2:3]
        vis = (pa[:, 0] >= 0) & (pa[:, 0] <= w - 1) & (pa[:, 1] >= 0) & (pa[:, 1] <= h - 1)
        if len(kb) == 0 or not vis.any():
            rows.append({"pair": name, "repeatability": None})
            continue
        ia = np.nonzero(vis)[0]
        best_j = np.zeros(len(ia), np.int64)
        best_d = np.full(len(ia), np.inf)
        for s in range(0, len(ia), 2048):
            d = np.linalg.norm(pa[ia[s:s + 2048], None] - kb.xy[None], axis=2)
            best_j[s:s + 2048] = d.argmin(axis=1)
            best_d[s:s + 2048] = d.min(axis=1)
        rep = best_d < tol
        # repeatability counts LOCATIONS: "multi_orient" puts several key-points (one per orientation)
        # at the same place, which must not be counted twice
        _, ua_idx = np.unique(np.round(ka.xy[ia], 3), axis=0, return_index=True)
        ub_xy, ub_inv = np.unique(np.round(kb.xy, 3), axis=0, return_inverse=True)
        ub_inv = ub_inv.ravel()
        # one-to-one: several original locations can fall within tol of the same copy location
        n_rep_loc = min(int(rep[ua_idx].sum()), len(np.unique(ub_inv[best_j[rep]])))
        # orientation error: against the closest orientation among the copy's key-points at that location
        A = T[:2, :2]
        da_vec = np.stack([np.cos(ka.angle[ia[rep]]), np.sin(ka.angle[ia[rep]])], axis=1) @ A.T
        expected = np.arctan2(da_vec[:, 1], da_vec[:, 0])
        groups = {}
        for j, g in enumerate(ub_inv):
            groups.setdefault(int(g), []).append(kb.angle[j])
        err = np.array([min((np.degrees(np.angle(np.exp(1j * (b - e)))) for b in groups[int(ub_inv[j])]), key=abs)
                        for j, e in zip(best_j[rep], expected)])
        ori[name] = err
        rows.append({"pair": name, "kp_visible_a": int(vis.sum()), "kp_b": len(kb),
                     "repeated": n_rep_loc,
                     "repeatability": float(n_rep_loc / max(1, min(len(ua_idx), len(ub_xy)))),
                     "median_abs_orientation_error_deg": float(np.median(np.abs(err))) if len(err) else None,
                     "frac_orientation_error_gt_10deg": float(np.mean(np.abs(err) > 10)) if len(err) else None})
    return rows, ori


def keep_decision(rule, before, after):
    """Auto rule: keep if total correct matches grows by >= min_gain_frac of the previous total
    (and at least 1) and the mean precision does not drop by more than max_precision_drop."""
    gain = after["total_correct"] - before["total_correct"]
    need = max(1, int(np.ceil(rule.get("min_gain_frac", 0.01) * before["total_correct"])))
    pb, pa = before["mean_precision"] or 0.0, after["mean_precision"] or 0.0
    return gain >= need and (pb - pa) <= rule.get("max_precision_drop", 0.02)


def run(ctx):
    e = ctx.ecfg
    fs = ctx.frameset("set1_default")
    idx = resolve_index(e.get("frame", "middle"), len(fs))
    g8 = fs.gray_u8(idx)
    base_key = f"{file_hash(fs.files[idx])}:e1b"
    pairs = _pairs(ctx, g8)
    order = validate(e.get("candidates", DEFAULT_ORDER))
    overrides = e.get("keep", {}) or {}
    rule = e.get("auto_rule", {"min_gain_frac": 0.01, "max_precision_drop": 0.02})
    failures = e.get("observed_failure", {}) or {}

    ctx.log(f"    frame {idx} ({fs.name(idx)}), {len(pairs)} test pairs, {len(order)} candidates")
    base = evaluate(ctx, g8, base_key, pairs, [])
    current, cur_res = [], base
    steps = [{"step": 0, "version": "baseline", "added": "-", "kept": "-", "total_correct": base["total_correct"],
              "mean_precision": base["mean_precision"], "delta_correct": None, "delta_precision": None,
              "kp_original": base["kp_original"], "decided_by": "-"}]
    per_rows = [dict(p, version="baseline") for p in base["per_pair"]]
    tried = {}
    for k, cand in enumerate(order, 1):
        res = evaluate(ctx, g8, base_key, pairs, current + [cand])
        tried[cand] = res
        if cand in overrides:
            kept, by = bool(overrides[cand]), "experiments/e1b.json keep"
        else:
            kept, by = keep_decision(rule, cur_res, res), "auto rule"
        steps.append({"step": k, "version": "+".join(current + [cand]), "added": cand, "kept": kept,
                      "total_correct": res["total_correct"], "mean_precision": res["mean_precision"],
                      "delta_correct": res["total_correct"] - cur_res["total_correct"],
                      "delta_precision": (None if res["mean_precision"] is None or cur_res["mean_precision"] is None
                                          else res["mean_precision"] - cur_res["mean_precision"]),
                      "kp_original": res["kp_original"], "decided_by": by,
                      "source": IMPROVEMENTS[cand]["source"],
                      "observed_failure": failures.get(cand) or "(to be written by the student)"})
        per_rows += [dict(p, version="+".join(current + [cand])) for p in res["per_pair"]]
        ctx.log(f"    step {k}: +{cand:13s} total correct {cur_res['total_correct']} -> {res['total_correct']}"
                f"  {'KEPT' if kept else 'not kept'}")
        if kept:
            current, cur_res = current + [cand], res
    final = cur_res
    abl = []
    for imp in current:
        rest = [i for i in current if i != imp]
        r = evaluate(ctx, g8, base_key, pairs, rest)
        abl.append({"removed": imp, "total_correct": r["total_correct"], "mean_precision": r["mean_precision"],
                    "delta_correct_vs_final": r["total_correct"] - final["total_correct"],
                    "delta_precision_vs_final": (None if r["mean_precision"] is None or final["mean_precision"] is None
                                                 else r["mean_precision"] - final["mean_precision"])})
        per_rows += [dict(p, version=f"final-minus-{imp}") for p in r["per_pair"]]

    diag_b, ori_b = diagnostics(ctx, g8, base_key, pairs, [])
    diag_f, ori_f = diagnostics(ctx, g8, base_key, pairs, current)
    for r in diag_b:
        r["version"] = "baseline"
    for r in diag_f:
        r["version"] = "final"

    o = ctx.out
    o.save_table("table_steps", steps, ["step", "added", "kept", "decided_by", "total_correct", "delta_correct",
                                        "mean_precision", "delta_precision", "kp_original"],
                 title="Improvements added one at a time (correct matches summed over the 6 test pairs)")
    o.save_table("table_ablation", abl, ["removed", "total_correct", "delta_correct_vs_final", "mean_precision",
                                         "delta_precision_vs_final"],
                 title=f"Ablation from the final version {current or ['(baseline)']}")
    cols_pp = ["version", "pair", "kp_a", "kp_b", "matches", "correct", "precision"]
    o.save_table("table_per_pair", [r for r in per_rows if r["version"] in ("baseline", "+".join(current) or "baseline")],
                 cols_pp, title="Baseline vs final, per test pair")
    o.save_table("table_diagnostics", diag_b + diag_f,
                 ["version", "pair", "repeated", "repeatability", "median_abs_orientation_error_deg",
                  "frac_orientation_error_gt_10deg"], title="Failure diagnostics (spatially repeated key-points)")
    o.save_raw("raw_per_pair_all_versions.csv", per_rows)
    o.save_raw("raw_steps.json", {"steps": steps, "ablation": abl, "tried": tried, "final": current,
                                  "rule": rule, "overrides": overrides})
    save_json(o.path("recommended_sift.json"), {
        "improvements": current, "frame": fs.name(idx), "date": datetime.date.today().isoformat(),
        "selection": "auto rule / overrides in experiments/e1b.json, see table_steps",
        "note": "Apply with `python main.py --freeze-descriptor` once you agree with the selection."})

    names = ["baseline"] + [s["added"] for s in steps[1:]]
    o.add_figure(plots.line_plot(list(range(len(steps))), {"total correct (all tried)": [s["total_correct"] for s in steps]},
                                 "Correct matches after each step", "step (0 = baseline)", "correct matches (6 pairs)",
                                 o.path("fig_steps_correct.png"), ctx.banner), "total correct matches per step: " + ", ".join(names))
    o.add_figure(plots.line_plot(list(range(len(steps))), {"mean precision": [s["mean_precision"] for s in steps]},
                                 "Mean precision after each step", "step (0 = baseline)", "precision",
                                 o.path("fig_steps_precision.png"), ctx.banner), "mean precision per step")
    pp = [p["pair"] for p in base["per_pair"]]
    o.add_figure(plots.grouped_bar(pp, {"baseline": [p["correct"] for p in base["per_pair"]],
                                        "final": [p["correct"] for p in final["per_pair"]]},
                                   "Correct matches per test pair", "correct matches",
                                   o.path("fig_baseline_vs_final.png"), ctx.banner), "baseline vs final per pair")
    if abl:
        o.add_figure(plots.grouped_bar([a["removed"] for a in abl],
                                       {"change in correct matches": [a["delta_correct_vs_final"] for a in abl]},
                                       "Ablation: removing one improvement from the final version",
                                       "change in total correct", o.path("fig_ablation.png"), ctx.banner),
                     "ablation")
    import matplotlib.pyplot as plt
    rot_names = [n for n in ori_b if n.startswith("rot")]
    if rot_names:
        fig, axes = plt.subplots(1, len(rot_names), figsize=(3.2 * len(rot_names), 2.6), squeeze=False)
        for ax, n in zip(axes[0], rot_names):
            ax.hist(ori_b[n], bins=np.arange(-30, 31, 2), color=plots.color(0), label="baseline", alpha=0.8)
            if n in ori_f:
                ax.hist(ori_f[n], bins=np.arange(-30, 31, 2), color=plots.color(1), label="final", alpha=0.6)
            ax.set_title(n, loc="left")
            ax.set_xlabel("orientation error (deg)")
        axes[0][0].set_ylabel("repeated key-points")
        axes[0][0].legend()
        o.add_figure(plots.save(fig, o.path("fig_orientation_error.png"), ctx.banner),
                     "orientation error of repeated key-points on the rotated copies")

    measured = [f"frame {idx} ({fs.name(idx)}); baseline total correct {base['total_correct']}, "
                f"mean precision {base['mean_precision']}",
                f"final version {current or '(baseline)'}: total correct {final['total_correct']}, "
                f"mean precision {final['mean_precision']}",
                "candidates not kept: " + (", ".join(c for c in order if c not in current) or "none"),
                "selection rule: " + ("overrides " + str(overrides) + "; " if overrides else "") + f"auto {rule}"]
    o.write_notes(measured, [
        "For each kept improvement: the failure you OBSERVED in the baseline (diagnostics, figures) that motivated it",
        "Check each citation against the paper (sift_variants.py lists the sources)",
        "Which improvements did not help, and why?",
        "Final descriptor chosen for E2-E9 (then run `python main.py --freeze-descriptor`)"],
        extra="Sources: see src/sift_variants.py. 'observed_failure' entries come only from experiments/e1b.json.")
