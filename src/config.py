"""Configuration files and workspace paths.

The code root holds config/pipeline.json (pipeline defaults) and experiments/*.json (one file per
experiment). A workspace holds the data and results; by default it is the code root. A synthetic
workspace (for verification only) is marked by SYNTHETIC_WORKSPACE.json at its root.
"""
import copy
import datetime
import json
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent

FRAME_SETS = {
    "set1_default": {"set": 1, "args": ["--set", "1", "--overlap", "0.6"]},
    "set1_every5": {"set": 1, "args": ["--set", "1", "--every", "5"]},
    "set1_every15": {"set": 1, "args": ["--set", "1", "--every", "15"]},
    "set1_every30": {"set": 1, "args": ["--set", "1", "--every", "30"]},
    "set1_every60": {"set": 1, "args": ["--set", "1", "--every", "60"]},
    "set2_default": {"set": 2, "args": ["--set", "2", "--overlap", "0.6"]},
}

# which experiments need which data
REQUIREMENTS = {
    "baseline": {"frames": ["set1_default"], "checkpoints": []},
    "e1a": {"frames": ["set1_default"], "checkpoints": ["set1_default"]},
    "e1b": {"frames": ["set1_default"], "checkpoints": []},
    "e2": {"frames": ["set1_default"], "checkpoints": []},
    "e3": {"frames": ["set1_default"], "checkpoints": ["set1_default"]},
    "e4": {"frames": ["set1_default"], "checkpoints": []},
    "e5": {"frames": ["set1_default"], "checkpoints": []},
    "e6": {"frames": ["set1_default"], "checkpoints": []},
    "e7": {"frames": ["set1_every5", "set1_every15", "set1_every30", "set1_every60"],
           "checkpoints": ["set1_every60"]},
    "e8": {"frames": ["set1_default"], "checkpoints": []},
    "e9": {"frames": ["set2_default"], "checkpoints": []},
}
EXPERIMENTS = ["e1a", "e1b", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9"]


def deep_update(base, upd):
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def strip_comments(d):
    if isinstance(d, dict):
        return {k: strip_comments(v) for k, v in d.items() if not str(k).startswith("_")}
    return d


def load_pipeline_config(path=None):
    p = Path(path) if path else CODE_ROOT / "config" / "pipeline.json"
    with open(p, encoding="utf-8") as f:
        return strip_comments(json.load(f))


def load_experiment_config(name):
    p = CODE_ROOT / "experiments" / f"{name}.json"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return strip_comments(json.load(f))


class Workspace:
    def __init__(self, root=None):
        self.root = Path(root).resolve() if root else CODE_ROOT
        self.videos = self.root / "data" / "videos"
        self.frames = self.root / "data" / "frames"
        self.checkpoints = self.root / "data" / "checkpoints"
        self.results = self.root / "results"
        self.logs = self.root / "logs"
        self.cache = self.results / "_cache"

    @property
    def synthetic(self):
        return (self.root / "SYNTHETIC_WORKSPACE.json").exists()

    def frames_dir(self, name):
        return self.frames / name

    def checkpoint_file(self, name):
        return self.checkpoints / f"{name}.json"

    def result_dir(self, name):
        d = self.results / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def predictions_file(self):
        # predictions are always the student's own file in the code root
        return CODE_ROOT / "logs" / "predictions.md"


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")
