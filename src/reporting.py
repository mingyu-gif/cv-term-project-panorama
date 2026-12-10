"""Saving results: JSON/CSV/Markdown tables, run metadata, experiment status."""
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np

SYNTHETIC_BANNER = "SYNTHETIC DATA - code verification only, NOT a result of the assignment"
CODE_ROOT = Path(__file__).resolve().parent.parent


def jsonable(o):
    """Convert numpy types; NaN -> null, +-inf -> "inf"/"-inf"."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    if isinstance(o, Path):
        return str(o)
    return o


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, indent=2, ensure_ascii=False)
    return str(path)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [jsonable(r) for r in rows]
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    return str(path)


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(f):
        return "-"
    if math.isinf(f):
        return "inf"
    if abs(f) >= 1000 or f == int(f) and abs(f) < 1e6:
        return f"{f:.0f}" if f == int(f) else f"{f:.1f}"
    return f"{f:.{nd}g}"


def md_table(rows, cols, headers=None, nd=3):
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c), nd) for c in cols) + " |")
    return "\n".join(out)


def source_hash(files=None):
    """Hash of the implementation sources (cache keys and provenance)."""
    files = files or sorted((CODE_ROOT / "src").rglob("*.py"))
    h = hashlib.sha1()
    for p in files:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def file_hash(path, n=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def environment_info():
    import cv2
    import matplotlib
    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "opencv": cv2.__version__, "matplotlib": matplotlib.__version__,
        "command": " ".join([os.path.basename(sys.argv[0])] + sys.argv[1:]),
        "source_hash": source_hash(),
    }


class ExperimentOutput:
    """One results folder: config, environment, raw data, tables, figures, notes and status."""

    def __init__(self, out_dir, name, synthetic=False):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.synthetic = synthetic
        self.tables, self.figures, self.raw = [], [], []
        self.banner = SYNTHETIC_BANNER if synthetic else None

    def path(self, fname):
        return self.dir / fname

    def save_config(self, cfg):
        save_json(self.path("config_used.json"), cfg)
        save_json(self.path("environment.json"), environment_info())

    def save_raw(self, fname, obj):
        p = save_json(self.path(fname), obj) if fname.endswith(".json") else save_csv(self.path(fname), obj)
        self.raw.append(Path(p).name)
        return p

    def save_table(self, stem, rows, cols, headers=None, title=None, nd=3):
        save_csv(self.path(stem + ".csv"), rows, cols)
        md = md_table(rows, cols, headers, nd)
        text = (f"**{title}**\n\n" if title else "") + md + "\n"
        if self.banner:
            text = f"> **{self.banner}**\n\n" + text
        (self.path(stem + ".md")).write_text(text, encoding="utf-8")
        self.tables.append((stem, title, md))
        return md

    def add_figure(self, path, caption):
        self.figures.append((Path(path).name, caption))

    def save_status(self, status, reasons=(), todo=()):
        save_json(self.path("status.json"), {"experiment": self.name, "status": status,
                                             "reasons": list(reasons), "user_actions": list(todo),
                                             "synthetic_workspace": self.synthetic})

    def write_notes(self, measured, interpretation_prompts, extra=""):
        """notes.md: measured facts (generated) and empty interpretation sections for the user."""
        lines = [f"# {self.name} - results summary", ""]
        if self.banner:
            lines += [f"> **{self.banner}**", ""]
        lines += ["## Measured (generated from the saved statistics)", ""]
        lines += [f"- {m}" for m in measured] + [""]
        for stem, title, md in self.tables:
            lines += [f"### {title or stem}", "", md, ""]
        if self.figures:
            lines += ["## Figures", ""] + [f"- `{f}` - {c}" for f, c in self.figures] + [""]
        if self.raw:
            lines += ["## Raw data", ""] + [f"- `{r}`" for r in self.raw] + [""]
        lines += ["## Interpretation (write this yourself; keep measurement and inference separate)", ""]
        lines += [f"- {q}\n  - _(to be written by the student)_" for q in interpretation_prompts]
        if extra:
            lines += ["", extra]
        (self.path("notes.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
