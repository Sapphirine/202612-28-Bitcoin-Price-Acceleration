"""Two real fast breaks from 2026, one that ran and one that failed, drawn the way the rule sees them.

    python -m analysis.example --raw 'data/raw/*.csv.gz' --events results/local --out results/figures
"""
import argparse
import os

import numpy as np
import pandas as pd

from analysis.build_local import read_raw
from analysis.lab import TEST_START, load
from analysis.style import BLUE, INK, MUTED, ORANGE, panels, plt, save, set_scale
from btcx.config import MINUTE_MS
from btcx.indicators import regularize


def pick(ev, quantile):
    target = ev["gross_ret"].quantile(quantile)
    return ev.iloc[(ev["gross_ret"] - target).abs().to_numpy().argmin()]


def draw(ax, base, row, title, labels, before=30, after=45):
    i = int((row["ts"] - base["ts"].iloc[0]) // MINUTE_MS) + 1            # the fill bar
    sl = slice(i - before, i + after)
    o, h, l, c = (base[k].to_numpy()[sl] for k in ("open", "high", "low", "close"))
    ma = base["close"].rolling(20).mean().to_numpy()[sl]
    ref = row["entry_px"]
    bps = lambda x: 1e4 * (x / ref - 1.0)
    x = np.arange(-before, after)
    up = c >= o
    for mask, color in ((up, BLUE), (~up, ORANGE)):
        ax.vlines(x[mask], bps(l[mask]), bps(h[mask]), color=color, lw=0.8, zorder=3)
        ax.vlines(x[mask], bps(np.minimum(o, c)[mask]), bps(np.maximum(o, c)[mask]), color=color, lw=3.2, zorder=4)
    ax.plot(x, bps(ma), color=INK, lw=1.4, zorder=2, label="20-minute average")
    held = int(row["bars_held"])
    ex = 1e4 * row["gross_ret"]
    leader = dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=2, shrinkB=6)
    for (px, py), text, where in (((0, 0), "enter", labels[0]), ((held, ex), "exit %+.0f bps\nafter %d min" % (ex, held), labels[1])):
        ax.plot([px], [py], marker="^" if text == "enter" else "v", ms=9, mfc=INK, mec="white", mew=1.2, linestyle="none", zorder=6)
        ax.annotate(text, (px, py), xytext=where, textcoords="data", ha="center", va="center", fontsize=8.5, color=INK,
                    arrowprops=leader, zorder=7)
    ax.set_title(title)
    ax.set_xlabel("minutes from the entry")
    ax.set_xlim(-before - 1, after)
    ax.grid(axis="x", visible=False)
    return bps(l).min(), bps(h).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    set_scale(args.scale)
    base = regularize(read_raw(args.raw))
    ev = load(args.events + "/events_stop.parquet", features=False)
    ev = ev[(ev["ts"] >= TEST_START) & (ev["etype"] == "A") & (ev["dir"] > 0) & (ev["bars_held"] <= 40)]
    atr_bps = 1e4 * ev["atr_at_signal"] / ev["entry_px"]
    ev = ev[(atr_bps > 4) & (atr_bps < 8)]
    good, bad = pick(ev, 0.985), pick(ev, 0.35)
    fig, axes = panels(1, 2, figsize=(9.4, 3.9), sharey=True)
    lo1, hi1 = draw(axes[0], base, good, "A break that ran", ((-12, 30), (38, 14)))
    lo2, hi2 = draw(axes[1], base, bad, "A break that failed", ((-10, 44), (9, 58)))
    axes[0].set_ylabel("price, basis points from the entry")
    axes[0].set_ylim(min(lo1, lo2) - 5, max(hi1, hi2) + 8)
    handles = [plt.Line2D([], [], color=BLUE, lw=5, solid_capstyle="butt"), plt.Line2D([], [], color=ORANGE, lw=5, solid_capstyle="butt"),
               plt.Line2D([], [], color=INK, lw=1.4)]
    axes[0].legend(handles, ["up minute", "down minute", "20-minute average"], loc="upper left", fontsize=8, handlelength=1.2)
    os.makedirs(args.out, exist_ok=True)
    save(fig, os.path.join(args.out, "example_breaks.png"))
    for name, r in (("ran", good), ("failed", bad)):
        print(name, pd.to_datetime(r["ts"], unit="ms"), "gross bps %.1f" % (1e4 * r["gross_ret"]), "held", int(r["bars_held"]))


if __name__ == "__main__":
    main()
