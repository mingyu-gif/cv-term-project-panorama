"""Static report figures (matplotlib, Agg backend).

Style: categorical colours in a fixed order (never cycled past 8), one y-axis per chart, thin
marks, recessive grid, a legend whenever there are >= 2 series, text in neutral ink.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np                                  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
GOOD, CRITICAL = "#0ca30c", "#d03b3b"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 2.0,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def color(i):
    if i >= len(SERIES):
        raise ValueError("more than 8 series: fold into 'Other' or use small multiples")
    return SERIES[i]


def banner(fig, text):
    if text:
        fig.text(0.5, 1.0, text, ha="center", va="bottom", fontsize=9, color=CRITICAL, weight="bold")


def save(fig, path, banner_text=None):
    banner(fig, banner_text)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def grouped_bar(categories, series, title, ylabel, path, banner_text=None, log=False, annotate=False,
                ylim=None):
    """series: dict name -> list of values (None = missing, drawn as a gap)."""
    cats = list(categories)
    names = list(series)
    n = len(names)
    x = np.arange(len(cats))
    width = 0.8 / max(n, 1)
    fig, ax = plt.subplots(figsize=(max(4.5, 0.55 * len(cats) * max(n, 1) + 1.5), 3.2))
    for k, name in enumerate(names):
        vals = np.array([np.nan if v is None else float(v) for v in series[name]])
        pos = x - 0.4 + width * (k + 0.5)
        bars = ax.bar(pos, np.nan_to_num(vals, nan=0.0), width * 0.92, color=color(k), label=name,
                      edgecolor=SURFACE, linewidth=0.8)
        for b, v in zip(bars, vals):
            if np.isnan(v):
                b.set_alpha(0)
        if annotate:
            for p, v in zip(pos, vals):
                if np.isfinite(v):
                    ax.text(p, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=0 if len(cats) < 8 else 45, ha="center" if len(cats) < 8 else "right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)
    if n >= 2:
        ax.legend(ncol=min(n, 4), loc="upper left", bbox_to_anchor=(0, -0.15 if len(cats) < 8 else -0.3))
    return save(fig, path, banner_text)


def line_plot(xs, series, title, xlabel, ylabel, path, banner_text=None, log=False, markers=True,
              errors=None):
    """series: dict name -> y list (same length as xs, or (x, y) tuples); errors: dict name -> std."""
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for k, (name, ys) in enumerate(series.items()):
        if isinstance(ys, tuple):
            xv, yv = ys
        else:
            xv, yv = xs, ys
        yv = np.array([np.nan if v is None else float(v) for v in yv])
        ax.plot(xv, yv, color=color(k), label=name, marker="o" if markers else None, markersize=4)
        if errors and name in errors:
            e = np.array([np.nan if v is None else float(v) for v in errors[name]])
            ax.fill_between(xv, yv - e, yv + e, color=color(k), alpha=0.15, linewidth=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    if log:
        ax.set_yscale("log")
    if len(series) >= 2:
        ax.legend(ncol=min(len(series), 4), loc="upper left", bbox_to_anchor=(0, -0.18))
    return save(fig, path, banner_text)


def heatmap(matrix, row_labels, col_labels, title, path, fmt="{:.1f}", banner_text=None, cbar_label=""):
    m = np.array(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(1.2 + 1.0 * len(col_labels), 0.9 + 0.6 * len(row_labels)))
    im = ax.imshow(m, cmap=SEQ, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.grid(False)
    vmax = np.nanmax(m) if np.isfinite(m).any() else 1
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if np.isfinite(m[i, j]):
                ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.6 * vmax else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.05)
    cb.set_label(cbar_label)
    ax.set_title(title, loc="left")
    return save(fig, path, banner_text)


def image_grid(images, titles, path, ncols=3, banner_text=None, suptitle=None, cell=3.2):
    n = len(images)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * 0.75 * nrows + 0.3), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, img, t in zip(axes.ravel(), images, titles):
        ax.imshow(np.clip(img, 0, 1) if img.dtype != np.uint8 else img, cmap="gray" if img.ndim == 2 else None,
                  interpolation="nearest")
        ax.set_title(t, fontsize=8, loc="left")
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return save(fig, path, banner_text)


def matches_figure(img_a, img_b, xy_a, xy_b, good, path, title, banner_text=None, max_lines=300, seed=0):
    """Side-by-side frames with match lines; good (bool) -> green, bad -> red, None -> blue."""
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]
    H = max(ha, hb)
    canvas = np.ones((H, wa + wb + 10, 3), np.float32)
    def rgb(im):
        return np.repeat(im[..., None], 3, axis=2) if im.ndim == 2 else im
    canvas[:ha, :wa] = rgb(img_a)
    canvas[:hb, wa + 10:] = rgb(img_b)
    fig, ax = plt.subplots(figsize=(9, 9 * H / (wa + wb + 10) + 0.4))
    ax.imshow(np.clip(canvas, 0, 1))
    ax.axis("off")
    n = len(xy_a)
    idx = np.arange(n)
    if n > max_lines:
        idx = np.sort(np.random.default_rng(seed).choice(n, max_lines, replace=False))
    for i in idx:
        c = "#2a78d6" if good is None else (GOOD if good[i] else CRITICAL)
        ax.plot([xy_a[i, 0], xy_b[i, 0] + wa + 10], [xy_a[i, 1], xy_b[i, 1]], color=c, linewidth=0.5, alpha=0.8)
    ax.set_title(title, loc="left", fontsize=9)
    return save(fig, path, banner_text)
