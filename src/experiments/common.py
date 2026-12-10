"""Shared plumbing for the experiments: data checks, features, outputs, status."""
import time
import traceback

import numpy as np

from .. import checkpoints as cpmod
from ..config import (REQUIREMENTS, Workspace, load_experiment_config, load_pipeline_config, deep_update,
                      FRAME_SETS)
from ..pipeline import FrameSet, FeatureCache, frameset_features, feature_settings
from ..reporting import ExperimentOutput

RESULT_DIRS = {"baseline": "baseline", "e1a": "E1a", "e1b": "E1b", "e2": "E2", "e3": "E3", "e4": "E4",
               "e5": "E5", "e6": "E6", "e7": "E7", "e8": "E8", "e9": "E9"}

TITLES = {"baseline": "Baseline panorama (Set 1)", "e1a": "E1a Detector: Harris vs SIFT",
          "e1b": "E1b Improving SIFT", "e2": "E2 Ratio test", "e3": "E3 Homography estimation",
          "e4": "E4 RANSAC iterations and threshold", "e5": "E5 Warping", "e6": "E6 Blending",
          "e7": "E7 Frame interval", "e8": "E8 Reference frame", "e9": "E9 Parallax (Set 2)"}


class MissingData(Exception):
    def __init__(self, reasons, todo):
        super().__init__("; ".join(reasons))
        self.reasons, self.todo = list(reasons), list(todo)


def frames_todo(name):
    return (f"Put the video in data/videos/set{FRAME_SETS[name]['set']}/ and run "
            f"`python main.py --prepare-videos` (creates data/frames/{name}/)")


class Context:
    def __init__(self, name, ws=None, overrides=None, pipeline_cfg_path=None, log=print):
        self.name = name
        self.ws = ws or Workspace()
        self.cfg = load_pipeline_config(pipeline_cfg_path)
        self.ecfg = deep_update(load_experiment_config(name), overrides or {})
        self.out = ExperimentOutput(self.ws.results / RESULT_DIRS[name], TITLES[name], self.ws.synthetic)
        self.cache = FeatureCache(self.ws.cache / "features")
        self.log = log
        self.banner = self.out.banner
        self.status_extra = []        # (status, reason, todo) of parts that could not run

    # data -----------------------------------------------------------------------------------
    def frameset(self, name, min_frames=2):
        fs = FrameSet(self.ws.frames_dir(name))
        if len(fs) < min_frames:
            raise MissingData([f"data/frames/{name}/ has {len(fs)} frames (need >= {min_frames})"],
                              [frames_todo(name)])
        return fs

    def checkpoints(self, name, fs, required_pairs=None):
        """(dict or None, issues). Never invents points: missing file -> None."""
        path = self.ws.checkpoint_file(name)
        cp = cpmod.load(path)
        sizes = [fs.size(i) for i in range(len(fs))]
        pairs = required_pairs or [cpmod.pair_key(i) for i in range(len(fs) - 1)]
        issues = cpmod.validate(cp, sizes, pairs) if cp is not None else [f"{path} not found"]
        return cp, issues

    def features(self, fs, detector=None, cfg=None, indices=None):
        s = feature_settings(cfg or self.cfg, detector)
        return frameset_features(fs, s, self.cache, indices)

    def defer(self, status, reason, todo):
        self.status_extra.append((status, reason, todo))


def run(name, module, ws=None, overrides=None, log=print):
    """Run one experiment module; always writes status.json. Returns the status dict."""
    ctx = Context(name, ws, overrides, log=log)
    t0 = time.time()
    log(f"\n=== {TITLES[name]} ===  -> {ctx.out.dir}")
    if ctx.ws.synthetic:
        log("    [synthetic workspace: outputs are for code verification only]")
    try:
        ctx.out.save_config({"pipeline": ctx.cfg, "experiment": ctx.ecfg, "workspace": str(ctx.ws.root),
                             "requirements": REQUIREMENTS.get(name)})
        module.run(ctx)
    except MissingData as e:
        ctx.out.save_status("missing_data", e.reasons, e.todo)
        log("    NOT RUN - missing data:")
        for r in e.reasons:
            log(f"      - {r}")
        for t in e.todo:
            log(f"      -> {t}")
        return {"experiment": name, "status": "missing_data", "reasons": e.reasons, "todo": e.todo}
    except Exception as e:                                   # keep going with other experiments
        tb = traceback.format_exc()
        ctx.out.save_status("error", [repr(e)], ["see error.txt"])
        (ctx.out.dir / "error.txt").write_text(tb, encoding="utf-8")
        log(f"    ERROR: {e!r}\n{tb}")
        return {"experiment": name, "status": "error", "reasons": [repr(e)]}
    if ctx.status_extra:
        status = "partial"
        reasons = [f"{s}: {r}" for s, r, _ in ctx.status_extra]
        todo = [t for _, _, t in ctx.status_extra]
    else:
        status, reasons, todo = "complete", [], []
    ctx.out.save_status(status, reasons, todo)
    dt = time.time() - t0
    log(f"    status: {status} ({dt:.1f} s)")
    for r in reasons:
        log(f"      - {r}")
    for t in todo:
        log(f"      -> {t}")
    return {"experiment": name, "status": status, "reasons": reasons, "todo": todo, "seconds": dt}


def mean_or_none(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def std_or_none(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.std(v)) if v else None


def precision(ok):
    """Precision = correct / matches; None (NA) when there are no matches."""
    return float(np.mean(ok)) if len(ok) else None


def resolve_index(spec, n):
    if spec in (None, "middle"):
        return (n - 1) // 2
    if spec == "first":
        return 0
    if spec == "last":
        return n - 1
    return int(spec)


def pipeline_homographies(ctx, fs, cfg=None):
    """Pairwise RANSAC homographies of a frame set with the pipeline settings."""
    from ..pipeline import pairwise_homographies
    cfg = cfg or ctx.cfg
    feats = ctx.features(fs, cfg=cfg)
    res = pairwise_homographies(feats, len(fs), cfg)
    return res, [r["H"] for r in res], feats


def crop(img, cx, cy, size):
    h, w = img.shape[:2]
    x0 = int(np.clip(cx - size // 2, 0, max(0, w - size)))
    y0 = int(np.clip(cy - size // 2, 0, max(0, h - size)))
    return img[y0:y0 + size, x0:x0 + size], (x0, y0)
