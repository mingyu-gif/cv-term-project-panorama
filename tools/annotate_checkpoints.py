#!/usr/bin/env python3
"""Mark check points by hand on the extracted frames (assignment Section 2.3).

    python tools/annotate_checkpoints.py --frames set1_default          # GUI
    python tools/annotate_checkpoints.py --frames set1_every60           # anchor pairs for E7
    python tools/annotate_checkpoints.py --frames set2_default --mode nearfar   # optional, E9
    python tools/annotate_checkpoints.py --frames set1_default --export-sheets  # no GUI available
    python tools/annotate_checkpoints.py --frames set1_default --validate       # check + overlay images

GUI controls
  left click          mark a point in one frame, then the same physical spot in the other frame
  drag a point        move it (click within a few pixels of an existing point)
  right click         delete the point under the cursor
  u / backspace       undo the last click or point
  n / p (or -> / <-)  next / previous frame pair
  l                   (nearfar mode) toggle the label near/far for new points
  s                   save            q   save and quit
  toolbar zoom/pan    zoom in for precise clicks (clicks are ignored while zoom/pan is active)
Points are saved as {"0-1": [[x, y, x', y'], ...], ...} in pixels of the extracted frames.
Choose the points yourself, spread over the overlap - never take them from the matcher's output.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                        # noqa: E402

from src.annotation import AnnotationSession              # noqa: E402
from src.config import Workspace                          # noqa: E402
from src import checkpoints as cpmod                      # noqa: E402
from src.pipeline import FrameSet                         # noqa: E402


def output_path(ws, frames, mode, out=None):
    if out:
        return Path(out)
    return ws.checkpoint_file(frames + ("_nearfar" if mode == "nearfar" else ""))


def make_session(fs, mode, n_required, existing):
    sizes = [fs.size(i) for i in range(len(fs))]
    s = AnnotationSession(len(fs), sizes, n_required, mode)
    if existing and Path(existing).exists():
        with open(existing, encoding="utf-8") as f:
            s.load(json.load(f))
    return s


class _Key:
    def __init__(self, key):
        self.key = key


class AnnotatorGUI:
    MARK = {"near": "#eb6834", "far": "#2a78d6", None: "#eda100"}

    KEYS = ("n", "p", "u", "s", "q", "l", "left", "right", "backspace")

    def __init__(self, fs, session, out_path):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button
        self.plt = plt
        # matplotlib's default shortcuts use some of our keys ('p' = pan, 's' = save dialog, 'l' = log
        # scale, arrows = view history, 'q' = close): remove them so only our handlers react
        for name in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[name] = [k for k in plt.rcParams[name] if k not in self.KEYS]
        self.fs, self.s, self.out = fs, session, out_path
        self.fig, self.axes = plt.subplots(1, 2, figsize=(15, 6.6))
        self.fig.subplots_adjust(bottom=0.13, top=0.84, left=0.02, right=0.98, wspace=0.04)
        try:
            self.fig.canvas.manager.set_window_title(f"check points - {fs.dir.name}")
        except AttributeError:
            pass
        # on-screen buttons (work even when the keyboard focus is elsewhere)
        self.buttons = []
        specs = [("< prev pair (p)", lambda e: self.on_key(_Key("p"))),
                 ("next pair > (n)", lambda e: self.on_key(_Key("n"))),
                 ("undo (u)", lambda e: self.on_key(_Key("u"))),
                 ("save (s)", lambda e: self.on_key(_Key("s"))),
                 ("save & quit (q)", lambda e: self.on_key(_Key("q")))]
        for k, (label, cb) in enumerate(specs):
            bax = self.fig.add_axes([0.02 + k * 0.125, 0.02, 0.115, 0.06])
            b = Button(bax, label)
            b.on_clicked(cb)
            self.buttons.append(b)
        self.drag = None
        self.msg = "click a spot in the left frame, then the same spot in the right frame"
        self.cache = {}
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self.on_press)
        c.mpl_connect("button_release_event", self.on_release)
        c.mpl_connect("motion_notify_event", self.on_motion)
        c.mpl_connect("key_press_event", self.on_key)
        c.mpl_connect("close_event", self.on_close)
        self.redraw(new_images=True)

    def image(self, i):
        if i not in self.cache:
            self.cache[i] = self.fs.rgb(i)
        return self.cache[i]

    def toolbar_busy(self):
        tb = getattr(self.fig.canvas, "toolbar", None)
        return bool(tb is not None and getattr(tb, "mode", ""))

    def redraw(self, new_images=False):
        s = self.s
        i, j = s.frames()
        for side, (ax, f) in enumerate(zip(self.axes, (i, j))):
            if new_images:
                ax.clear()
                ax.imshow(self.image(f), interpolation="nearest")
                ax.set_title(self.fs.name(f), loc="left", fontsize=9)
            for art in list(ax.lines) + list(ax.texts):
                art.remove()
            for k, p in enumerate(s.points[s.key]):
                col = self.MARK.get(p[4] if len(p) > 4 else None, "#eda100")
                ax.plot(p[2 * side], p[2 * side + 1], "+", color=col, markersize=14, markeredgewidth=1.6)
                ax.plot(p[2 * side], p[2 * side + 1], "o", mfc="none", color=col, markersize=9,
                        markeredgewidth=2.2 if k == s.selected else 0.8)
                ax.text(p[2 * side] + 6, p[2 * side + 1] - 6, str(k + 1), color=col, fontsize=10, weight="bold")
            if s.pending and s.pending[0] == side:
                ax.plot(s.pending[1], s.pending[2], "x", color="#e34948", markersize=12, markeredgewidth=2)
        done = sum(s.complete(k) for k in s.keys)
        lab = f"   new label: {s.label}" if s.mode == "nearfar" else ""
        self.fig.suptitle(f"pair {s.key}  ({s.idx + 1}/{len(s.keys)})   points: {len(s.points[s.key])}/"
                          f"{s.n_required}   complete pairs: {done}/{len(s.keys)}{lab}\n{self.msg}\n"
                          "keys (click this window first): n/p next/prev pair  u undo  s save  q save & quit"
                          + ("  l near/far" if s.mode == "nearfar" else "")
                          + "  |  right-click a point: delete, drag a point: move",
                          fontsize=9, x=0.01, ha="left")
        self.fig.canvas.draw_idle()

    def side_of(self, event):
        for side, ax in enumerate(self.axes):
            if event.inaxes is ax:
                return side
        return None

    def pick_radius(self, side):
        ax = self.axes[side]
        x0, x1 = ax.get_xlim()
        w_px = ax.get_window_extent().width
        return 8.0 * abs(x1 - x0) / max(w_px, 1)            # 8 screen pixels in image units

    def on_press(self, event):
        side = self.side_of(event)
        if side is None or self.toolbar_busy() or event.xdata is None:
            return
        k = self.s.nearest(side, event.xdata, event.ydata, self.pick_radius(side))
        if event.button == 3:
            if k is not None:
                self.msg = self.s.delete(k)
                self.redraw()
            return
        if event.button != 1:
            return
        if k is not None and self.s.pending is None:
            self.s.selected = k
            self.drag = (k, side)
            self.msg = f"moving point {k + 1}"
        else:
            self.msg = self.s.click(side, event.xdata, event.ydata)
        self.redraw()

    def on_motion(self, event):
        if self.drag is None or event.xdata is None or self.side_of(event) != self.drag[1]:
            return
        self.s.move(self.drag[0], self.drag[1], event.xdata, event.ydata)
        self.redraw()

    def on_release(self, event):
        if self.drag is not None:
            self.msg = f"point {self.drag[0] + 1} moved"
            self.drag = None
            self.redraw()

    def on_key(self, event):
        k = event.key
        if k in ("n", "right"):
            self.s.go(1)
            self.msg = "next pair"
            self.redraw(new_images=True)
        elif k in ("p", "left"):
            self.s.go(-1)
            self.msg = "previous pair"
            self.redraw(new_images=True)
        elif k in ("u", "backspace"):
            self.msg = self.s.undo()
            self.redraw()
        elif k == "l":
            self.msg = f"new points are labelled '{self.s.toggle_label()}'"
            self.redraw()
        elif k == "s":
            self.msg = f"saved to {self.s.save(self.out, self.fs.dir)}"
            self.redraw()
        elif k == "q":
            self.s.save(self.out, self.fs.dir)
            self.plt.close(self.fig)

    def on_close(self, event):
        if self.s.dirty:
            self.s.save(self.out, self.fs.dir)
            print(f"saved to {self.out}")

    def show(self):
        self.plt.show()


def export_sheets(fs, out_json, sheet_dir):
    """No GUI: side-by-side pair images with a pixel grid + an empty JSON template to fill by hand."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sheet_dir.mkdir(parents=True, exist_ok=True)
    for i in range(len(fs) - 1):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
        for ax, f in zip(axes, (i, i + 1)):
            ax.imshow(fs.rgb(f))
            w, h = fs.size(f)
            ax.set_xticks(np.arange(0, w, 100))
            ax.set_yticks(np.arange(0, h, 100))
            ax.grid(color="white", alpha=0.35, linewidth=0.5)
            ax.set_title(fs.name(f), loc="left")
        fig.suptitle(f"pair {i}-{i + 1}: read exact pixel coordinates with an image viewer; grid = 100 px", x=0.01, ha="left")
        fig.savefig(sheet_dir / f"pair_{i:02d}-{i + 1:02d}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    template = Path(str(out_json).replace(".json", ".template.json"))
    if not template.exists():
        with open(template, "w", encoding="utf-8") as f:
            json.dump({f"{i}-{i + 1}": [] for i in range(len(fs) - 1)}, f, indent=1)
    print(f"sheets in {sheet_dir}/, template {template}")
    print("Fill five [x, y, x', y'] entries per pair (x, y in frame i; x', y' in frame i+1), save the file as "
          f"{out_json}, then run --validate.")


def validate(fs, path, mode="pairs", render_dir=None):
    sizes = [fs.size(i) for i in range(len(fs))]
    keys = [f"{i}-{i + 1}" for i in range(len(fs) - 1)]
    if mode == "nearfar":
        nf = cpmod.load_nearfar(path)
        if nf is None:
            print(f"{path}: not found")
            return False
        print(f"{path}: near/far points per pair: " + ", ".join(f"{k}: " + "/".join(str(len(v)) for v in d.values())
                                                                for k, d in nf.items()))
        return True
    cp = cpmod.load(path)
    issues = cpmod.validate(cp, sizes, keys)
    if issues:
        print(f"{path}: {len(issues)} issue(s)")
        for s in issues:
            print("  -", s)
    else:
        print(f"{path}: OK - {len(keys)} pairs, >= 5 points each, inside the frames")
    for w in cpmod.warnings(cp, keys):
        print("  note:", w)
    if cp is not None:
        for k in keys:
            if k in cp and len(cp[k]) >= 5:
                _, info = cpmod.manual_homography(cp[k])
                r = info.get("fit_residual_px") or []
                if r:
                    print(f"  {k}: {len(cp[k])} points, residual of the point-only homography "
                          f"mean {np.mean(r):.1f} px / max {np.max(r):.1f} px")
    if cp is not None and render_dir is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        render_dir.mkdir(parents=True, exist_ok=True)
        for k in keys:
            if k not in cp:
                continue
            i, j = (int(t) for t in k.split("-"))
            Hm, info = cpmod.manual_homography(cp[k]) if len(cp[k]) >= 4 else (None, {})
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
            for side, (ax, f) in enumerate(zip(axes, (i, j))):
                ax.imshow(fs.rgb(f))
                for n, p in enumerate(cp[k]):
                    ax.plot(p[2 * side], p[2 * side + 1], "+", color="#eda100", markersize=14, markeredgewidth=1.6)
                    ax.text(p[2 * side] + 6, p[2 * side + 1] - 6, str(n + 1), color="#eda100", weight="bold")
                ax.axis("off")
            fr = info.get("fit_residual_max_px")
            fig.suptitle(f"pair {k}: {len(cp[k])} points; max residual of the homography fitted to these points: "
                         f"{'n/a' if fr is None else f'{fr:.2f} px'} (several px = check for a mis-clicked point)",
                         x=0.01, ha="left")
            fig.savefig(render_dir / f"check_{k}.png", dpi=100, bbox_inches="tight")
            plt.close(fig)
        print(f"overlay images: {render_dir}/ (verify every number sits on the same physical spot)")
    return not issues


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="set1_default", help="frame set name under data/frames/ or a folder path")
    ap.add_argument("--workspace", default=None)
    ap.add_argument("--mode", choices=["pairs", "nearfar"], default="pairs")
    ap.add_argument("--points", type=int, default=5, help="points required per pair (default 5)")
    ap.add_argument("--out", default=None, help="output JSON (default data/checkpoints/<frames>.json)")
    ap.add_argument("--export-sheets", action="store_true", help="no GUI: write pair images + JSON template")
    ap.add_argument("--validate", action="store_true", help="check the JSON and render overlay images")
    a = ap.parse_args(argv)
    ws = Workspace(a.workspace)
    fdir = Path(a.frames) if Path(a.frames).is_dir() else ws.frames_dir(a.frames)
    name = fdir.name
    fs = FrameSet(fdir)
    if len(fs) < 2:
        print(f"{fdir}: fewer than 2 frames. Run `python main.py --prepare-videos` first.")
        return 1
    out = output_path(ws, name, a.mode, a.out)
    if a.validate:
        return 0 if validate(fs, out, a.mode, ws.checkpoints / f"{out.stem}_check") else 1
    if a.export_sheets:
        export_sheets(fs, out, ws.checkpoints / f"{name}_sheets")
        return 0
    try:
        import matplotlib
        if matplotlib.get_backend().lower() == "agg":
            matplotlib.use("TkAgg")
    except Exception:
        pass
    session = make_session(fs, a.mode, a.points, out)
    try:
        gui = AnnotatorGUI(fs, session, out)
    except Exception as e:
        print(f"Could not open a window ({e!r}). Use --export-sheets for the no-GUI workflow.")
        return 1
    print(f"Annotating {len(fs) - 1} pairs of {fdir} -> {out}")
    gui.show()
    if any(len(v) for v in session.points.values()):
        session.save(out, fs.dir)
    print("points per pair:", session.summary())
    validate(fs, out, a.mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
