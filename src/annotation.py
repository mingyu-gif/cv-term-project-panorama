"""State of a check-point annotation session (GUI-independent, unit-tested).

The user clicks the same physical spot in frame i (left) and frame i+1 (right); each completed
click pair is stored as [x, y, x', y'] in pixel coordinates of the extracted frames. Nothing here
proposes or pre-fills points from the matcher: the points must be chosen by hand (assignment 2.3).

mode "pairs"   -> {"0-1": [[x, y, x', y'], ...], ...}          (assignment format)
mode "nearfar" -> {"0-1": {"near": [...], "far": [...]}, ...}    (optional, E9)
"""
import datetime
import json
from pathlib import Path


class AnnotationSession:
    def __init__(self, n_frames, sizes, n_required=5, mode="pairs", labels=("near", "far"), pairs=None):
        self.n_frames = n_frames
        self.sizes = sizes                      # list of (w, h)
        self.n_required = n_required
        self.mode = mode
        self.labels = list(labels)
        self.label = self.labels[0]
        self.keys = pairs or [f"{i}-{i + 1}" for i in range(n_frames - 1)]
        self.points = {k: [] for k in self.keys}          # entries: [x, y, x2, y2] (+ label in nearfar mode)
        self.idx = 0
        self.pending = None                                # (side, x, y) waiting for the other frame
        self.selected = None                               # index into the current pair
        self.dirty = False

    # navigation -----------------------------------------------------------------------------
    @property
    def key(self):
        return self.keys[self.idx]

    def frames(self, key=None):
        i, j = (int(t) for t in (key or self.key).split("-"))
        return i, j

    def go(self, delta):
        self.pending = None
        self.selected = None
        self.idx = max(0, min(len(self.keys) - 1, self.idx + delta))

    # editing --------------------------------------------------------------------------------
    def _inside(self, side, x, y):
        f = self.frames()[side]
        w, h = self.sizes[f]
        return 0 <= x <= w - 1 and 0 <= y <= h - 1

    def click(self, side, x, y):
        """A click on side 0 (frame i) or 1 (frame i+1). Returns a short message."""
        if not self._inside(side, x, y):
            return "outside the image - ignored"
        x, y = round(float(x), 2), round(float(y), 2)
        if self.pending is None:
            self.pending = (side, x, y)
            return f"marked in {'left' if side == 0 else 'right'} frame; now click the same spot in the other frame"
        pside, px, py = self.pending
        if pside == side:
            self.pending = (side, x, y)                    # re-click on the same side replaces it
            return "pending point moved"
        a = (px, py) if pside == 0 else (x, y)
        b = (x, y) if pside == 0 else (px, py)
        entry = [a[0], a[1], b[0], b[1]]
        if self.mode == "nearfar":
            entry.append(self.label)
        self.points[self.key].append(entry)
        self.pending = None
        self.dirty = True
        n = len(self.points[self.key])
        return (f"pair {self.key}: point {n} saved"
                + (" - enough points: press n (or 'next pair') for the next pair" if n >= self.n_required else ""))

    def undo(self):
        if self.pending is not None:
            self.pending = None
            return "pending click removed"
        if self.points[self.key]:
            self.points[self.key].pop()
            self.dirty = True
            self.selected = None
            return "last point removed"
        return "nothing to undo"

    def delete(self, k):
        if 0 <= k < len(self.points[self.key]):
            self.points[self.key].pop(k)
            self.dirty = True
            self.selected = None
            return f"point {k + 1} deleted"
        return "no such point"

    def move(self, k, side, x, y):
        if not self._inside(side, x, y) or not (0 <= k < len(self.points[self.key])):
            return False
        p = self.points[self.key][k]
        p[2 * side], p[2 * side + 1] = round(float(x), 2), round(float(y), 2)
        self.dirty = True
        return True

    def nearest(self, side, x, y, radius):
        best, bd = None, radius
        for k, p in enumerate(self.points[self.key]):
            d = ((p[2 * side] - x) ** 2 + (p[2 * side + 1] - y) ** 2) ** 0.5
            if d <= bd:
                best, bd = k, d
        return best

    def toggle_label(self):
        if self.mode == "nearfar":
            self.label = self.labels[(self.labels.index(self.label) + 1) % len(self.labels)]
        return self.label

    # status / io ----------------------------------------------------------------------------
    def complete(self, key=None):
        key = key or self.key
        pts = self.points[key]
        if self.mode == "nearfar":
            return all(sum(1 for p in pts if p[4] == lab) >= 1 for lab in self.labels)
        return len(pts) >= self.n_required

    def summary(self):
        return {k: len(v) for k, v in self.points.items()}

    def to_json(self):
        if self.mode == "nearfar":
            return {k: {lab: [p[:4] for p in v if p[4] == lab] for lab in self.labels} for k, v in self.points.items()}
        return {k: [list(p[:4]) for p in v] for k, v in self.points.items()}

    def load(self, data):
        for k, v in (data or {}).items():
            if k.startswith("_") or k not in self.points:
                continue
            if self.mode == "nearfar" and isinstance(v, dict):
                self.points[k] = [list(p[:4]) + [lab] for lab, pts in v.items() for p in pts]
            elif self.mode == "pairs" and isinstance(v, list):
                self.points[k] = [list(map(float, p[:4])) for p in v]
        self.dirty = False

    def save(self, path, frames_dir=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=1)
        meta = {"frames_dir": str(frames_dir) if frames_dir else None, "mode": self.mode,
                "saved": datetime.datetime.now().isoformat(timespec="seconds"),
                "coordinates": "pixels of the extracted frames (x right, y down, pixel centres at integers)",
                "format": "{'i-j': [[x, y, x2, y2], ...]}: (x, y) in frame i, (x2, y2) in frame j",
                "points_per_pair": self.summary(), "tool": "tools/annotate_checkpoints.py"}
        with open(path.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        self.dirty = False
        return str(path)
