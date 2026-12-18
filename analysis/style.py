"""Shared look of the static figures (matplotlib): thin marks, hairline grid, text in text colours."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.transforms import IdentityTransform

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e8e8e8"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]      # fixed order, validated with the dataviz checker
DPI = 200
PX = DPI / 100.0                                           # one "design pixel" in output pixels

plt.rcParams.update({
    "figure.dpi": DPI, "savefig.dpi": DPI, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


SCALE = 1.0        # < 1 draws the same figure on a smaller canvas, so text is larger once it is placed on a slide


def set_scale(k):
    global SCALE
    SCALE = float(k)


def new(width=8.0, height=4.5, **kw):
    fig, ax = plt.subplots(figsize=(width * SCALE, height * SCALE), **kw)
    return fig, ax


def panels(nrows, ncols, figsize, **kw):
    return plt.subplots(nrows, ncols, figsize=(figsize[0] * SCALE, figsize[1] * SCALE), **kw)


def bars(ax, positions, values, color=BLUE, horizontal=False, thickness_px=18, base=0.0):
    """Thin bars with a 4px rounded data-end and a square baseline. Call after the axis limits are final."""
    fig = ax.figure
    fig.canvas.draw()
    half = thickness_px * PX / 2
    radius = 4 * PX
    for pos, val in zip(positions, values):
        if val is None or val != val:
            continue
        if horizontal:
            (x0, y), (x1, _) = ax.transData.transform([(base, pos), (val, pos)])
            lo, hi = sorted((x0, x1))
            rect = (lo, y - half, hi - lo, 2 * half)
            square = (x0 if val >= base else x0 - min(radius, hi - lo), y - half, min(radius, hi - lo), 2 * half)
        else:
            (x, y0), (_, y1) = ax.transData.transform([(pos, base), (pos, val)])
            lo, hi = sorted((y0, y1))
            rect = (x - half, lo, 2 * half, hi - lo)
            square = (x - half, y0 if val >= base else y0 - min(radius, hi - lo), 2 * half, min(radius, hi - lo))
        if rect[2] <= 0 or rect[3] <= 0:
            continue
        r = min(radius, rect[2] / 2, rect[3] / 2)
        fig.add_artist(FancyBboxPatch((rect[0] + r, rect[1] + r), rect[2] - 2 * r, rect[3] - 2 * r,
                                      boxstyle="round,pad=%f" % r, transform=IdentityTransform(), fc=color, ec="none",
                                      mutation_aspect=1, zorder=3))
        fig.add_artist(Rectangle(square[:2], square[2], square[3], transform=IdentityTransform(), fc=color, ec="none",
                                 zorder=3))


def marker(ax, x, y, color, radius_px=3.6):
    """A dot with a surface ring, drawn above the bars made by ``bars`` (same pixel-space layer)."""
    fig = ax.figure
    cx, cy = ax.transData.transform((x, y))
    fig.add_artist(Circle((cx, cy), (radius_px + 1.4) * PX, transform=IdentityTransform(), fc=SURFACE, ec="none", zorder=4))
    fig.add_artist(Circle((cx, cy), radius_px * PX, transform=IdentityTransform(), fc=color, ec="none", zorder=5))


def end_label(ax, x, y, text, dx=6, dy=0, **kw):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center", ha="left", color=INK,
                fontsize=8.5, **kw)


def dot(ax, x, y, color):
    ax.plot([x], [y], marker="o", ms=6.5, mfc=color, mec=SURFACE, mew=1.6, zorder=5, linestyle="none")


def reference(ax, value, text, horizontal=True, color=MUTED):
    if horizontal:
        ax.axhline(value, color=color, lw=0.9, zorder=1)
        ax.annotate(text, (1.0, value), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=7.5, color=MUTED)
    else:
        ax.axvline(value, color=color, lw=0.9, zorder=1)
        ax.annotate(text, (value, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2), textcoords="offset points",
                    ha="left", va="top", fontsize=7.5, color=MUTED)


def save(fig, path, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
