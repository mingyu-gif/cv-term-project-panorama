#!/usr/bin/env python3
"""2026-2 Computer Vision term project - panorama pipeline and experiments.

Typical order (see README.md):
  python main.py --self-test            # provided files + unit/integration tests + API check
  python main.py --synthetic-demo       # whole pipeline on synthetic frames (not project data)
  python main.py --prepare-videos       # extract frames from data/videos/set1, set2 (extract_frames.py)
  python main.py --annotate --frames set1_default    # hand-mark 5 check points per pair
  python main.py --annotate --frames set1_every60    # anchor pairs for E7
  python main.py --status               # what is ready / missing
  python main.py --e1a ... --e9         # one experiment each
  python main.py --freeze-descriptor    # after E1b: fix the SIFT version used by E2-E9
  python main.py --all-experiments      # E1a..E9, then --baseline
  python main.py --baseline             # final Set 1 panorama
"""
import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import Workspace, REQUIREMENTS, EXPERIMENTS, FRAME_SETS, CODE_ROOT  # noqa: E402
from src.reporting import save_json  # noqa: E402

PROVIDED = ["extract_frames.py", "test_pairs.py"]
PRED_MARKER = "TODO-PREDICTION"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
def self_test(ws, quick=False):
    report = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "checks": []}

    def add(name, ok, detail=""):
        report["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail and not ok else ""))

    print("Provided files")
    ref = json.loads((ROOT / "tools" / "provided_files.json").read_text())
    for f in PROVIDED:
        p = ROOT / f
        add(f"{f} present and unmodified (md5)", p.exists() and md5(p) == ref[f], f"md5 {md5(p) if p.exists() else 'missing'}")
    r = subprocess.run([sys.executable, "test_pairs.py"], cwd=ROOT, capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("self-check")]
    add("python test_pairs.py (provided self-check)", r.returncode == 0 and len(lines) == 6, r.stdout + r.stderr)
    report["test_pairs_output"] = r.stdout
    print("    " + "\n    ".join(r.stdout.strip().splitlines()))
    r = subprocess.run([sys.executable, "extract_frames.py", "--help"], cwd=ROOT, capture_output=True, text=True)
    add("python extract_frames.py --help", r.returncode == 0 and "--every" in r.stdout, r.stderr)
    ff = shutil.which("ffmpeg")
    print(f"  [INFO] ffmpeg: {'found at ' + ff if ff else 'NOT installed'} (optional - only needed for HEVC .mov "
          "files that OpenCV cannot open, via --prepare-videos --ffmpeg)")
    report["ffmpeg"] = bool(shutil.which("ffmpeg"))
    print("Forbidden OpenCV API check")
    r = subprocess.run([sys.executable, "tools/check_forbidden_api.py"], cwd=ROOT, capture_output=True, text=True)
    add("pipeline uses OpenCV only for I/O, colour conversion, drawing", r.returncode == 0, r.stdout)
    print("    " + r.stdout.strip().splitlines()[-1])
    print("Unit / integration tests (tests/, incl. tests/crosscheck)")
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    t0 = time.time()
    res = unittest.TextTestRunner(verbosity=1, stream=sys.stdout).run(suite)
    add(f"{res.testsRun} tests", res.wasSuccessful(),
        "; ".join(str(t[0]) for t in res.failures + res.errors))
    report["tests"] = {"run": res.testsRun, "failures": len(res.failures), "errors": len(res.errors),
                       "seconds": round(time.time() - t0, 1),
                       "failed": [str(t[0]) for t in res.failures + res.errors]}
    out = ws.result_dir("self_test")
    save_json(out / "report.json", report)
    ok = all(c["ok"] for c in report["checks"])
    lines = ["# Self-test report", "", f"date: {report['date']}", ""] + \
            [f"- {'PASS' if c['ok'] else 'FAIL'} - {c['check']}" for c in report["checks"]] + \
            ["", "```", report.get("test_pairs_output", "").strip(), "```"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nself-test: {'ALL PASSED' if ok else 'FAILURES'} -> {out / 'report.md'}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------
def predictions_status():
    p = CODE_ROOT / "logs" / "predictions.md"
    if not p.exists():
        return {e: False for e in EXPERIMENTS}
    text = p.read_text(encoding="utf-8")
    out = {}
    for e in EXPERIMENTS:
        tag = f"<!-- {e.upper()} -->"
        if tag not in text:
            out[e] = False
            continue
        sec = text.split(tag, 1)[1].split("<!-- E", 1)[0]
        out[e] = PRED_MARKER not in sec
    return out


def readiness(ws):
    from src.pipeline import FrameSet
    from src import checkpoints as cpmod
    frames = {}
    for name in FRAME_SETS:
        fs = FrameSet(ws.frames_dir(name))
        frames[name] = len(fs)
    cps = {}
    for name in ("set1_default", "set1_every60"):
        fs = FrameSet(ws.frames_dir(name))
        if len(fs) < 2:
            cps[name] = "no frames yet"
            continue
        cp = cpmod.load(ws.checkpoint_file(name))
        if cp is None:
            cps[name] = "missing"
            continue
        iss = cpmod.validate(cp, [fs.size(i) for i in range(len(fs))], [cpmod.pair_key(i) for i in range(len(fs) - 1)])
        cps[name] = "ok" if not iss else f"{len(iss)} issue(s)"
    return frames, cps


def status(ws):
    from src.prepare import find_video
    print(f"workspace: {ws.root}" + ("  [SYNTHETIC]" if ws.synthetic else ""))
    for sid in (1, 2):
        try:
            v = find_video(ws, sid)
        except Exception as e:
            v = f"ERROR {e}"
        print(f"  video Set {sid}: {v or 'missing (put it in data/videos/set%d/)' % sid}")
    frames, cps = readiness(ws)
    print("  frames:")
    for k, n in frames.items():
        print(f"    {k:14s} {n:3d} frames" + ("" if n else "   <- run --prepare-videos"))
    print("  check points (hand-marked):")
    for k, s in cps.items():
        print(f"    {k:14s} {s}" + ("" if s == "ok" else f"   <- python main.py --annotate --frames {k}"))
    print("  " + descriptor_note())
    pred = predictions_status()
    print("  predictions written in logs/predictions.md: " +
          " ".join(f"{e}:{'yes' if v else 'NO'}" for e, v in pred.items()))
    print("  results:")
    from src.experiments.common import RESULT_DIRS
    for e in ["baseline"] + EXPERIMENTS:
        sp = ws.results / RESULT_DIRS[e] / "status.json"
        st = json.loads(sp.read_text())["status"] if sp.exists() else "not run"
        print(f"    {e:9s} {st}")
    return 0


def descriptor_note():
    cfg = json.loads((CODE_ROOT / "config" / "pipeline.json").read_text())
    fr = cfg.get("descriptor_frozen") or {}
    imp = cfg["sift"].get("improvements") or []
    if fr.get("date"):
        return f"SIFT version for E2-E9/baseline: {imp} (frozen {fr['date']} from {fr.get('source')})"
    return (f"SIFT version for E2-E9/baseline: {imp or '[] (lecture baseline)'} - NOT frozen from E1b yet. "
            "Intended order: --e1a, --e1b, --freeze-descriptor, then the rest.")


def preflight(ws, force=False):
    frames, cps = readiness(ws)
    problems = []
    for e in EXPERIMENTS:
        for f in REQUIREMENTS[e]["frames"]:
            if frames.get(f, 0) < 2:
                problems.append(f"{e}: frames {f} missing")
        for c in REQUIREMENTS[e]["checkpoints"]:
            if cps.get(c) != "ok":
                problems.append(f"{e}: check points {c}: {cps.get(c)}")
    pred = predictions_status()
    missing_pred = [e for e, v in pred.items() if not v]
    print("Pre-flight:")
    print("  " + descriptor_note())
    for p in sorted(set(problems)):
        print("  -", p)
    if missing_pred and not ws.synthetic:
        print(f"  - predictions not written yet for: {', '.join(missing_pred)} (logs/predictions.md)")
    if not problems and (not missing_pred or ws.synthetic):
        print("  everything is in place")
    if missing_pred and not ws.synthetic and not force:
        print("\nThe assignment asks for a prediction BEFORE each experiment. Write them in logs/predictions.md "
              f"(remove the {PRED_MARKER} marker of each section), or re-run with --force.")
        return False
    return True


def run_experiment(name, ws, log=print):
    from src.experiments import MODULES
    from src.experiments.common import run
    if name != "baseline" and not ws.synthetic:
        pred = predictions_status().get(name)
        if not pred:
            log(f"  note: no prediction for {name.upper()} in logs/predictions.md yet (write it before looking at results)")
    return run(name, MODULES[name], ws, log=log)


def freeze_descriptor(ws, cfg_path=None):
    rec = ws.results / "E1b" / "recommended_sift.json"
    if not rec.exists():
        print(f"{rec} not found - run `python main.py --e1b` first")
        return 1
    r = json.loads(rec.read_text())
    if ws.synthetic and cfg_path is None:
        print(f"Refusing: {ws.root} is a SYNTHETIC workspace. Its E1b selection ({r['improvements']}) must not "
              "become the descriptor of the real experiments (config/pipeline.json is shared).")
        return 1
    cfgp = Path(cfg_path) if cfg_path else CODE_ROOT / "config" / "pipeline.json"
    cfg = json.loads(cfgp.read_text())
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    shutil.copy(cfgp, cfgp.with_name(f"pipeline.backup-{stamp}.json"))
    cfg["sift"]["improvements"] = r["improvements"]
    cfg["descriptor_frozen"] = {"source": str(rec.relative_to(ws.root)) if rec.is_relative_to(ws.root) else str(rec),
                                "date": datetime.date.today().isoformat(), "improvements": r["improvements"]}
    cfgp.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"config/pipeline.json: sift.improvements = {r['improvements']} (backup: pipeline.backup-{stamp}.json)")
    print("E2-E9 and --baseline now use this descriptor. Re-run them if they were run before.")
    return 0


# ---------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true", help="provided files, tests, forbidden-API check")
    g.add_argument("--synthetic-demo", action="store_true", help="pipeline on synthetic frames (not project data)")
    g.add_argument("--prepare-videos", action="store_true", help="extract all frame sets with extract_frames.py")
    g.add_argument("--check-capture", action="store_true", help="Section 2.1 check of every summary.json")
    g.add_argument("--annotate", action="store_true", help="hand-mark check points (GUI)")
    g.add_argument("--validate-checkpoints", action="store_true", help="check a check-point JSON + overlays")
    g.add_argument("--status", action="store_true", help="what is ready / missing")
    g.add_argument("--baseline", action="store_true", help="final Set 1 panorama")
    for e in EXPERIMENTS:
        g.add_argument(f"--{e}", action="store_true", help=f"run experiment {e.upper()}")
    g.add_argument("--all-experiments", action="store_true", help="E1a..E9 then the baseline")
    g.add_argument("--freeze-descriptor", action="store_true", help="apply results/E1b/recommended_sift.json")
    ap.add_argument("--workspace", default=None, help="data/results root (default: this folder)")
    ap.add_argument("--frames", default="set1_default", help="frame set for --annotate/--validate-checkpoints")
    ap.add_argument("--mode", choices=["pairs", "nearfar"], default="pairs", help="--annotate mode")
    ap.add_argument("--export-sheets", action="store_true", help="--annotate without a GUI")
    ap.add_argument("--ffmpeg", action="store_true", help="--prepare-videos: convert HEVC with ffmpeg first")
    ap.add_argument("--hfov", type=float, default=None, help="--prepare-videos: horizontal FOV of your main lens")
    ap.add_argument("--only", nargs="*", default=None, help="--prepare-videos: subset of frame sets")
    ap.add_argument("--set2-overlap", type=float, default=None,
                    help="--prepare-videos: --overlap for set2_default (default: extract_frames.py's 0.6)")
    ap.add_argument("--set1-video", default=None)
    ap.add_argument("--set2-video", default=None)
    ap.add_argument("--force", action="store_true", help="--all-experiments: run even without predictions")
    a = ap.parse_args(argv)
    ws = Workspace(a.workspace)

    if a.self_test:
        return self_test(ws)
    if a.synthetic_demo:
        from src.demo import run_demo
        run_demo(ws)
        return 0
    if a.prepare_videos:
        from src.prepare import prepare_videos
        rep = prepare_videos(ws, a.only, a.ffmpeg, a.hfov, None, a.set1_video, a.set2_video,
                             set2_overlap=a.set2_overlap)
        if rep["missing_videos"]:
            print("\nPut the video(s) in data/videos/set1/ and data/videos/set2/ (one file each), then re-run.")
        elif rep["ok"]:
            print("\nNext: python main.py --annotate --frames set1_default   (and --frames set1_every60)")
        return 0 if rep["ok"] and not rep["missing_videos"] else 1
    if a.check_capture:
        from src.capture import check_dir, format_report
        for name, spec in FRAME_SETS.items():
            rep = check_dir(ws.frames_dir(name), spec["set"])
            if rep:
                print(format_report(rep) + "\n")
        return 0
    if a.annotate or a.validate_checkpoints:
        sys.path.insert(0, str(ROOT / "tools"))
        import annotate_checkpoints as ann
        args = ["--frames", a.frames, "--mode", a.mode]
        if a.workspace:
            args += ["--workspace", a.workspace]
        if a.export_sheets:
            args.append("--export-sheets")
        if a.validate_checkpoints:
            args.append("--validate")
        return ann.main(args)
    if a.status:
        return status(ws)
    if a.freeze_descriptor:
        return freeze_descriptor(ws)
    if a.baseline:
        r = run_experiment("baseline", ws)
        return 0 if r["status"] in ("complete", "partial") else 1
    for e in EXPERIMENTS:
        if getattr(a, e):
            r = run_experiment(e, ws)
            return 0 if r["status"] in ("complete", "partial") else 1
    if a.all_experiments:
        if not preflight(ws, a.force):
            return 1
        results = [run_experiment(e, ws) for e in EXPERIMENTS + ["baseline"]]
        summ = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "workspace": str(ws.root),
                "synthetic": ws.synthetic, "results": results}
        save_json(ws.results / "all_experiments_summary.json", summ)
        print("\nSummary:")
        for r in results:
            print(f"  {r['experiment']:9s} {r['status']}" + (f"  ({'; '.join(r.get('reasons', []))})" if r.get("reasons") else ""))
        return 0 if all(r["status"] in ("complete", "partial") for r in results) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
