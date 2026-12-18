"""Static figures for the report and the slides, drawn from results/summary.json.

    python -m analysis.figures --results results

Every figure has one y-axis, thin marks, a legend when there are two or more series and few direct labels.
"""
import argparse
import json
import os

import numpy as np

from analysis.style import AQUA, BLUE, GRID, INK, MUTED, ORANGE, SERIES, bars, dot, marker, new, panels, plt, reference, save, set_scale

SHORT = {"p_lr": "Logistic regression", "p_rf": "Random forest", "p_gbt": "Gradient-boosted trees",
         "p_tab": "MLP on features", "p_seq": "Transformer on bars", "p_seq_tab": "Transformer + features"}
SET_NAME = {"stop": "Entries inside the minute", "trend": "Decision points at the bar close"}
SLIDES = False          # set by --scale < 1: larger text, titles left to the slide


def title(ax, text, short=None):
    if not SLIDES:
        ax.set_title(text)
    elif short:
        ax.set_title(short)


ENTRY_ORDER = ["stop_A", "close_A", "stop_B", "close_B"]
ENTRY_NAME = {"stop_A": "Fast break,\ninside the minute", "close_A": "Fast break,\nat the next open",
              "stop_B": "Pullback thrust,\ninside the minute", "close_B": "Pullback thrust,\nat the next open"}


def fig_edge_vs_fee(summary, out):
    """Mean result per trade before fees for the four ways of entering, against the fee."""
    data = summary["intuition"]
    fee = summary["fees"]["taker_round_trip_bps"]
    fig, ax = new(8.6, 3.9)
    y = np.arange(len(ENTRY_ORDER))[::-1]
    vals = [data[k]["gross_bps"] for k in ENTRY_ORDER]
    title(ax, "What one trade earns before fees, and what it costs")
    ax.set_yticks(y, [ENTRY_NAME[k] for k in ENTRY_ORDER])
    ax.set_xlim(-4.2, fee + 2.2)
    ax.set_ylim(-0.6, len(y) - 0.4)
    ax.set_xlabel("basis points per trade (1 bp = 0.01%), 2020-2026")
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK, lw=0.8, zorder=2)
    reference(ax, fee, "fee for a round trip: %.0f bps" % fee, horizontal=False)
    for yi, k in zip(y, ENTRY_ORDER):
        years = [r["gross_bps"] for r in data[k]["beliefs"]["Year"]]
        ax.plot(years, [yi - 0.27] * len(years), linestyle="none", marker="o", ms=4, mfc=MUTED, mec="white", mew=0.8, zorder=4)
    ax.plot([], [], linestyle="none", marker="o", ms=4, mfc=MUTED, mec="white", mew=0.8, label="each year, 2020 to 2026")
    ax.plot([], [], color=BLUE, lw=6, solid_capstyle="butt", label="seven-year mean")
    ax.legend(loc="lower right", fontsize=8, handlelength=1.0, bbox_to_anchor=(0.86, 0.0))
    fig.tight_layout()
    bars(ax, y + 0.08, vals, BLUE, horizontal=True, thickness_px=16)
    for yi, v in zip(y, vals):
        ax.annotate("%+.1f" % v, (max(v, 0), yi + 0.08), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    save(fig, os.path.join(out, "edge_vs_fee.png"), tight=False)


def fig_auc(summary, out):
    modes = [m for m in ("stop", "trend") if m in summary["modes"]]
    fig, axes = panels(1, len(modes), figsize=(9.2, 3.4), sharex=True)
    todo = []
    for ax, mode in zip(np.atleast_1d(axes), modes):
        models = summary["modes"][mode]["models"]
        names = [k for k in SHORT if k in models]
        y = np.arange(len(names))[::-1]
        vals = [models[k]["auc"]["test"] for k in names]
        title(ax, SET_NAME[mode], {"stop": "Inside the minute", "trend": "At the bar close"}[mode])
        ax.set_yticks(y, [SHORT[k] for k in names])
        ax.set_xlim(0.5, 0.70)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_xlabel("AUC on 2026 (0.5 = coin flip)")
        ax.grid(axis="y", visible=False)
        todo.append((ax, y, vals))
    fig.tight_layout()
    for ax, y, vals in todo:
        bars(ax, y, vals, BLUE, horizontal=True, thickness_px=14, base=0.5)
        for yi, v in zip(y, vals):
            ax.annotate("%.3f" % v, (v, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    save(fig, os.path.join(out, "auc_models.png"), tight=False)


def fig_size_not_direction(summary, out, mode="trend"):
    cal = summary["modes"][mode]["calibration_test"]
    fee = summary["fees"]["taker_round_trip_bps"]
    x = np.array([r["decile"] for r in cal])
    fig, axes = panels(1, 2, figsize=(9.4, 3.8))
    ax = axes[0]
    title(ax, "The model ranks the chance of a large move well...", "Chance of a large move")
    ax.plot(x, [100 * r["mean_prob"] for r in cal], color=BLUE, label="predicted")
    ax.plot(x, [100 * r["realised"] for r in cal], color=ORANGE, label="happened in 2026")
    for r in (cal[0], cal[-1]):
        dot(ax, r["decile"], 100 * r["realised"], ORANGE)
    ax.set_xticks(x)
    ax.set_xlabel("tenth of signals by model score (10 = highest)")
    ax.set_ylabel("% of trades that beat the fee")
    ax.set_ylim(0, max(100 * r["realised"] for r in cal) * 1.25)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    title(ax, "...but not its direction", "Size and result of the trade")
    ax.plot(x, [r["avg_abs_bps"] for r in cal], color=AQUA, label="average size of the move")
    ax.plot(x, [r["gross_bps"] for r in cal], color=BLUE, label="average result of the trade")
    dot(ax, cal[-1]["decile"], cal[-1]["gross_bps"], BLUE)
    dot(ax, cal[-1]["decile"], cal[-1]["avg_abs_bps"], AQUA)
    ax.annotate("%+.1f" % cal[-1]["gross_bps"], (10, cal[-1]["gross_bps"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
    ax.annotate("%.0f" % cal[-1]["avg_abs_bps"], (10, cal[-1]["avg_abs_bps"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8, zorder=2)
    reference(ax, fee, "fee: %.0f bps" % fee)
    ax.set_xticks(x)
    ax.set_xlabel("tenth of signals by model score (10 = highest)")
    ax.set_ylabel("basis points per trade, before fees")
    ax.set_ylim(-4, max(r["avg_abs_bps"] for r in cal) * 1.2)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, os.path.join(out, "size_not_direction.png"))


POLICY_SHORT = [
    ("Rule: every fast break and pullback thrust", "The rule, every signal"),
    ("Model picks the entry: top 10% of scores", "Model's top 10%"),
    ("Model picks the entry: top 5%", "Model's top 5%"),
    ("Model picks the entry: top 2%", "Model's top 2%"),
    ("Top 5% entry, leave only on a break the model rates above its median", "Top 5%, hold through weak breaks"),
    ("Top 5% entry, leave only on a break in the model's top quarter", "Top 5%, hold unless break in top 25%"),
    ("Top 5% entry, leave only on a break in the model's top 10%", "Top 5%, hold unless break in top 10%"),
    ("Rule inside the minute: every stop entry", "The rule, every signal"),
    ("Stop entries, model's top 10%", "Model's top 10%"),
    ("Stop entries, model's top 5%", "Model's top 5%"),
    ("Stop entries, model's top 2%", "Model's top 2%"),
]


def fig_policies(summary, out):
    rows = summary["policies"]["test"]
    short = dict(POLICY_SHORT)
    close = [r for r in rows if r["entries"] == "bar close"]
    inside = [r for r in rows if r["entries"] != "bar close"]
    part = close + inside
    y = np.concatenate([np.arange(len(close)), np.arange(len(inside)) + len(close) + 1.2])
    y = y.max() - y
    fig, ax = new(9.4, 5.0)
    title(ax, "2026, a year no model saw: every policy loses about the fee")
    ax.set_yticks(y, [short.get(r["policy"], r["policy"]) for r in part])
    ax.set_xlim(-12.5, 9.5)
    ax.set_ylim(-0.7, y.max() + 2.3)
    ax.set_xticks([-10, -5, 0, 5])
    ax.set_xlabel("basis points per trade")
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK, lw=0.8, zorder=2)
    for label, yy in (("Decided at the bar close", y[0] + 0.75), ("Entered inside the minute", y[len(close)] + 0.75)):
        ax.annotate(label, (-12.3, yy), fontsize=8.5, fontweight="bold", color=INK, va="center")
    ax.annotate("trades", (6.6, y.max() + 0.75), fontsize=8, color=MUTED, ha="right", va="center")
    ax.annotate("wins", (9.3, y.max() + 0.75), fontsize=8, color=MUTED, ha="right", va="center")
    for yi, r in zip(y, part):
        ax.annotate("{:,}".format(r["trades"]), (6.6, yi), fontsize=8.5, color=INK, ha="right", va="center")
        ax.annotate("%.0f%%" % (100 * r["win_net"]), (9.3, yi), fontsize=8.5, color=INK, ha="right", va="center")
    ax.plot([], [], color=BLUE, lw=6, solid_capstyle="butt", label="after the 10 bps fee")
    ax.plot([], [], linestyle="none", marker="o", ms=6.5, mfc=ORANGE, mec="white", mew=1.4, label="before fees")
    ax.legend(loc="upper left", fontsize=8, handlelength=1.0, ncol=2, borderaxespad=0.2)
    fig.tight_layout()
    bars(ax, y, [r["net_bps"] for r in part], BLUE, horizontal=True, thickness_px=12)
    for yi, r in zip(y, part):
        marker(ax, r["gross_bps"], yi, ORANGE)
    save(fig, os.path.join(out, "policies_test.png"), tight=False)


def fig_equity(summary, out):
    curves = summary["policies"]["curves_test"]
    fig, ax = new(8.6, 4.0)
    title(ax, "2026, the same size on every trade: the fee decides the result")
    spec = [("rule_net", BLUE, 2.0, "the rule, after fees", 0), ("model_top5_net", ORANGE, 2.0, "model's top 5%, after fees", 0),
            ("rule_gross", BLUE, 1.0, "the rule, before fees", -7), ("model_top5_gross", ORANGE, 1.0, "model's top 5%, before fees", 7)]
    t0 = min(curves[k]["ts"][0] for k, *_ in spec if curves.get(k, {}).get("ts"))
    for key, color, lw, label, dy in spec:
        c = curves.get(key)
        if not c or not c["ts"]:
            continue
        x = (np.array(c["ts"]) - t0) / 86.4e6 / 30.4
        ax.plot(x, c["cum_pct"], color=color, lw=lw, label=label, alpha=1.0 if lw > 1.5 else 0.75)
        ax.annotate("%+.0f%%" % c["cum_pct"][-1], (x[-1], c["cum_pct"][-1]), xytext=(5, dy), textcoords="offset points",
                    va="center", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8, zorder=2)
    ax.set_xlabel("months since 1 January 2026")
    ax.set_ylabel("cumulative result, % of the size of one trade")
    ax.set_xlim(0, 12.2)
    ax.set_ylim(top=140)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, os.path.join(out, "equity_test.png"))


def fig_exits(summary, out):
    rows = summary["exits"]["stop_A"]
    fig, ax = new(8.0, 4.4)
    title(ax, "Same 84,660 entries, sixteen exits: the exit trades win rate for payoff")
    w = np.linspace(0.2, 0.9, 200)
    ax.plot(100 * w, (1 - w) / w, color=MUTED, lw=1.0, label="zero edge: wins exactly pay for losses")
    xs, ys = [100 * r["win_gross"] for r in rows], [r["payoff"] for r in rows]
    ax.plot(xs, ys, linestyle="none", marker="o", ms=7, mfc=BLUE, mec="white", mew=1.5, zorder=5, label="one exit rule")
    label = {"close crosses MA20": ("exit when the close crosses the MA20", (46, 2), "center", "left"),
             "take profit 0.5 ATR / stop 2 ATR": ("small target, wide stop", (0, 12), "bottom", "center"),
             "after 3 bars": ("leave after 3 minutes", (4, 12), "bottom", "left"),
             "take profit 4.0 ATR / stop 1 ATR": ("large target, tight stop", (12, 8), "bottom", "left")}
    for r in rows:
        if r["exit"] in label:
            text, off, va, ha = label[r["exit"]]
            ax.annotate("%s\n%.0f%% wins, %+.1f bps before fees" % (text, 100 * r["win_gross"], r["gross_bps"]),
                        (100 * r["win_gross"], r["payoff"]), xytext=off, textcoords="offset points", fontsize=7.8,
                        color=INK, va=va, ha=ha)
    ax.set_xlabel("win rate before fees, %")
    ax.set_ylabel("average win / average loss")
    ax.set_xlim(20, 90)
    ax.set_ylim(0, 4.2)
    ax.legend(loc="lower left", fontsize=8)
    save(fig, os.path.join(out, "exits.png"))


def fig_timeframes(summary, out):
    rows = summary["timeframes"]
    fee = summary["fees"]["taker_round_trip_bps"]
    name = lambda m: "%d min" % m if m < 60 else ("%d h" % (m // 60) if m < 1440 else "1 day")
    fig, axes = panels(1, 2, figsize=(9.4, 3.8), gridspec_kw={"width_ratios": [7, 3]})
    for ax, part, title, ylim in ((axes[0], [r for r in rows if r["bar_min"] <= 120], "Bars of 1 minute to 2 hours", (-5, 13)),
                                  (axes[1], [r for r in rows if r["bar_min"] > 120], "4 hours to 1 day", (-80, 200))):
        x = np.arange(len(part))
        mean = np.array([r["gross_bps"] for r in part])
        se = np.array([abs(r["gross_bps"] / r["t_stat"]) if r["t_stat"] else 0.0 for r in part])
        ax.set_title(title)
        ax.vlines(x, mean - 1.96 * se, mean + 1.96 * se, color=BLUE, lw=1.4, zorder=3)
        ax.plot(x, mean, linestyle="none", marker="o", ms=7, mfc=BLUE, mec="white", mew=1.5, zorder=5)
        ax.axhline(0, color=INK, lw=0.8, zorder=2)
        if len(part) > 4:
            reference(ax, fee, "fee: %.0f bps" % fee)
        else:
            ax.axhline(fee, color=MUTED, lw=0.9, zorder=1)
            ax.annotate("fee", (0.02, fee), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                        ha="left", va="bottom", fontsize=7.5, color=MUTED)
        ax.set_xticks(x, [name(r["bar_min"]) for r in part])
        ax.set_xlim(-0.6, len(part) - 0.4)
        ax.set_ylim(*ylim)
        ax.grid(axis="x", visible=False)
        for xi, m in zip(x, mean):
            ax.annotate("%+.1f" % m if abs(m) < 10 else "%+.0f" % m, (xi, m), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8)
    axes[0].set_ylabel("basis points per trade before fees\n(mean and 95% interval)")
    if not SLIDES:
        fig.suptitle("Cross the MA20, leave on the cross back: the same rule on larger bars", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    save(fig, os.path.join(out, "timeframes.png"))


def fig_impulse(summary, out):
    rows = summary["direction"]["impulse"]
    fig, ax = new(8.0, 3.8)
    title(ax, "After a 1-minute bar of any size, price does not continue")
    x = np.arange(len(rows))
    ax.plot(x, [r["bps_5"] for r in rows], color=BLUE, label="next 5 minutes")
    ax.plot(x, [r["bps_15"] for r in rows], color=ORANGE, label="next 15 minutes")
    ax.plot(x, [r["bps_60"] for r in rows], color=AQUA, label="next 60 minutes")
    ax.axhline(0, color=INK, lw=0.8, zorder=2)
    ax.set_xticks(x, [r["body_atr"] for r in rows])
    ax.set_xlabel("size of the bar's body, in ATR (3.6 million bars, 2020-2026)")
    ax.set_ylabel("move in the bar's direction, bps")
    ax.set_ylim(-2, 2)
    ax.annotate("the fee is 10 bps, five times the height of this chart", (0.99, 0.04), xycoords="axes fraction", ha="right", fontsize=8, color=MUTED)
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    ax.grid(axis="x", visible=False)
    save(fig, os.path.join(out, "impulse.png"))


def fig_intuition(summary, out):
    data = summary["intuition"]
    specs = [("stop_A", "Length of the trend that was broken (bars)", "A longer trend before the break does not help", "fast break, inside the minute"),
              ("stop_B", "Which wave of the run", "Each later wave is worse", "pullback thrust, inside the minute"),
              ("stop_B", "4-hour and 24-hour trend", "Trading with the larger trend helps a little", "pullback thrust, inside the minute"),
              ("stop_A", "Volume of the signal bar against the last 20", "A volume spike adds nothing", "fast break, inside the minute")]
    fig, axes = panels(2, 2, figsize=(9.4, 5.6))
    todo = []
    for ax, (key, belief, title, sub) in zip(axes.ravel(), specs):
        rows = [r for r in data[key]["beliefs"][belief] if r["n"] >= 1000]     # tiny buckets are noise
        x = np.arange(len(rows))
        vals = [r["gross_bps"] for r in rows]
        ax.set_title(title)
        ax.set_xticks(x, [r["bucket"] for r in rows])
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_ylim(-2.2, 2.2)
        ax.axhline(0, color=INK, lw=0.8, zorder=2)
        ax.set_xlabel("%s  (%s)" % (belief.lower(), sub), fontsize=8)
        ax.grid(axis="x", visible=False)
        todo.append((ax, x, vals))
    for ax in axes[:, 0]:
        ax.set_ylabel("bps per trade before fees")
    fig.tight_layout()
    for ax, x, vals in todo:
        bars(ax, x, vals, BLUE, thickness_px=18)
        for xi, v in zip(x, vals):
            ax.annotate("0.0" if abs(v) < 0.05 else "%+.1f" % v, (xi, v), xytext=(0, 5 if v >= 0.05 else -11),
                        textcoords="offset points", ha="center", fontsize=8)
    save(fig, os.path.join(out, "intuition.png"), tight=False)


def fig_candle_gpt(summary, out):
    g = summary.get("candle_gpt")
    if not g:
        return
    t = g["results"]["test"]                 # token frequencies, Markov chain, CandleGPT
    fig, axes = panels(1, 2, figsize=(9.0, 3.4))
    names = ["Token frequencies\n(no context)", "Markov chain\n(last candle)", "CandleGPT\n(last %d candles)" % (g["context"] - 1)]
    ppl = [r["token_perplexity"] for r in t]
    acc = [100 * r["direction_acc"] for r in t]
    x = np.arange(3)
    for ax, title, vals, lim in ((axes[0], "Perplexity of the next candle (lower is better)", ppl, (0, max(ppl) * 1.2)),
                                 (axes[1], "Direction of the next candle guessed right, %", acc, (45, 56))):
        ax.set_title(title)
        ax.set_xticks(x, names)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(*lim)
        ax.grid(axis="x", visible=False)
    reference(axes[1], 50, "coin flip")
    fig.tight_layout()
    bars(axes[0], x, ppl, BLUE, thickness_px=22)
    bars(axes[1], x, acc, BLUE, thickness_px=22, base=45)
    for ax, vals, fmt in ((axes[0], ppl, "%.1f"), (axes[1], acc, "%.1f%%")):
        for xi, v in zip(x, vals):
            ax.annotate(fmt % v, (xi, v), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8.5)
    save(fig, os.path.join(out, "candle_gpt.png"), tight=False)


def fig_seconds_path(summary, out):
    """Mean path after the trigger of a stop entry, second by second, for four ways of getting in."""
    sec = summary["seconds"]
    fee = summary["fees"]["taker_round_trip_bps"]
    fig, ax = new(8.2, 4.4 if not SLIDES else 5.0)
    title(ax, "After the trigger: %s entries, %d days of 1-second data" % ("{:,}".format(sec["events"]["n"]), round(sec["data"]["days"])))
    names = ["stop order filled at its level", "market order one second after the trigger",
             "three seconds after the trigger", "five seconds after the trigger"]
    short = ["resting stop order, filled at its level", "market order 1 second later", "3 seconds later", "5 seconds later"]
    top = 0.0
    for name, label, color in zip(names, short, (BLUE, ORANGE, AQUA, "#f2a600")):
        rows = sec["path"][name]["by_horizon"]
        x = [r["seconds"] for r in rows]
        y = [r["bps"] for r in rows]
        ax.plot(x, y, color=color, label=label)
        top = max(top, max(y))
    ax.set_xscale("log")
    ticks = [1, 3, 10, 30, 60, 180, 600]
    ax.set_xticks(ticks, ["1 s", "3 s", "10 s", "30 s", "1 min", "3 min", "10 min"])
    ax.minorticks_off()
    ax.axhline(0, color=INK, lw=0.8, zorder=2)
    reference(ax, fee, "fee for a round trip: %.0f bps" % fee)
    ax.set_ylim(min(-1.5, ax.get_ylim()[0]), fee + 1.5)
    ax.set_xlabel("time after the stop level was touched")
    ax.set_ylabel("average move in the trade's direction, bps")
    ax.legend(loc="center left", fontsize=8, bbox_to_anchor=(0.0, 0.62))
    ax.grid(axis="x", visible=False)
    save(fig, os.path.join(out, "seconds_path.png"))


def fig_seconds_bursts(summary, out):
    """After a burst of k ATR within 10 seconds: continuation over the next seconds and minutes."""
    rows = [r for r in summary["seconds"]["bursts"] if r["window_s"] == 10]
    fee = summary["fees"]["taker_round_trip_bps"]
    fig, ax = new(8.0, 4.0 if not SLIDES else 4.8)
    title(ax, "Bursts inside 10 seconds: larger bursts carry further, but not past the fee")
    x = np.arange(len(rows))
    for key, label, color in (("bps_10", "next 10 seconds", BLUE), ("bps_60", "next minute", ORANGE), ("bps_300", "next 5 minutes", AQUA)):
        ax.plot(x, [r[key] for r in rows], color=color, label=label, marker="o", ms=6, mfc=color, mec="white", mew=1.4)
    ax.axhline(0, color=INK, lw=0.8, zorder=2)
    reference(ax, fee, "fee: %.0f bps" % fee)
    ax.set_xticks(x, ["%.1f ATR\n%s bursts" % (r["size_atr"], "{:,}".format(r["bursts"])) for r in rows])
    ax.set_xlabel("size of the move within 10 seconds")
    ax.set_ylabel("continuation, bps")
    ax.set_ylim(min(-1.5, ax.get_ylim()[0]), max(fee + 1.5, ax.get_ylim()[1]))
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, os.path.join(out, "seconds_bursts.png"))


def first(summary, *keys):
    """The first of these result sets that exists (the five-year run when it is there, else the 120 days)."""
    for k in keys:
        if k in summary:
            return summary[k]
    return None


def fig_seconds_cues(summary, out):
    """How often a fast move goes on, split by what a trader would look at."""
    c = first(summary, "seconds_5y_cues", "seconds_cues")
    if not c:
        return
    need = 100 * c["right_needed_after_fee_at_median_volatility"]["d6"]
    pick = [("every fast move", c["all"]["d6"]),
            ("after a compressed half hour", c["cues"]["compression_30m"]["groups"]["low"]["d6"]),
            ("after a back-and-forth fight", c["cues"]["back_and_forth"]["groups"]["high"]["d6"]),
            ("breaks the 15-minute range", c["cues"]["breaks_15m_range"]["groups"]["yes"]["d6"]),
            ("breaks the 1-hour range", c["cues"]["breaks_1h_range"]["groups"]["yes"]["d6"]),
            ("breaks the 4-hour range", c["cues"]["breaks_4h_range"]["groups"]["yes"]["d6"]),
            ("heavy volume", c["cues"]["volume_10s"]["groups"]["high"]["d6"]),
            ("volume all one way", c["cues"]["volume_one_sided"]["groups"]["high"]["d6"]),
            ("steady, no pullback", c["cues"]["steady_10s"]["groups"]["high"]["d6"]),
            ("large move", c["cues"]["size_of_move"]["groups"]["high"]["d6"]),
            ("with the 24-hour trend", c["cues"]["with_24h_trend"]["groups"]["yes"]["d6"]),
            ("against the last 30 minutes (a turn)", c["cues"]["same_way_as_last_30m"]["groups"]["no"]["d6"])]
    for k, v in c["setups"].items():
        if k.startswith("compressed fight") and v["d6"].get("n", 0) >= 30:
            pick.append(("compressed fight + 1-hour break + one-sided volume", v["d6"]))
    fig, ax = new(8.4, 4.9 if not SLIDES else 5.6)
    title(ax, "How often a fast move runs on before it comes back")
    y = np.arange(len(pick))[::-1]
    vals = [100 * r["right"] for _, r in pick]
    ax.set_yticks(y, [name for name, _ in pick])
    ax.set_xlim(40, max(80, need + 10))
    ax.set_ylim(-0.7, len(pick) - 0.3)
    ax.set_xlabel("share of moves that ran on first, %" if SLIDES else "share of moves that ran on first, %%\n%s fast moves in %s days, entered one second after the start" % (
        "{:,}".format(c["episodes"]), "{:,}".format(c["days"])))
    ax.grid(axis="y", visible=False)
    ax.axvline(50, color=MUTED, lw=0.9, zorder=1)
    ax.annotate("coin flip", (50, 0.0), xycoords=("data", "axes fraction"), xytext=(-4, 3), textcoords="offset points", ha="right", va="bottom",
                fontsize=7.5, color=MUTED)
    ax.axvline(need, color=ORANGE, lw=1.4, zorder=1)
    ax.annotate("needed to\npay the fee:\n%.0f%%" % need, (need, 0.5), xycoords=("data", "axes fraction"), xytext=(6, 0),
                textcoords="offset points", ha="left", va="center", fontsize=7.5, color=MUTED)
    for yi, v, (_, r) in zip(y, vals, pick):
        dot(ax, v, yi, BLUE)
        ax.annotate("%.1f%%" % v, (v, yi), xytext=(9, 0), textcoords="offset points", va="center", ha="left", fontsize=8.5, color=INK)
    save(fig, os.path.join(out, "seconds_cues.png"))


def fig_seconds_confidence(summary, out):
    """The model's most confident signals against what the fee requires."""
    m = first(summary, "seconds_5y_model", "seconds_model")
    if not m:
        return
    names = [k for k in ("d6", "d3") if k in m["targets"]][:2]
    fig, axes = panels(1, len(names), figsize=(4.6 * len(names), 3.9 if not SLIDES else 4.6), squeeze=False)
    for ax, name in zip(axes[0], names):
        lv = [x for x in m["targets"][name]["levels"] if x.get("trades", 0) >= 20]
        x = np.arange(len(lv))
        right = [100 * r["win_before_fee"] for r in lv]
        need = [100 * r["win_rate_needed"] for r in lv]
        ax.plot(x, need, color=ORANGE, label="needed to pay the fee")
        ax.plot(x, right, color=BLUE, label="model was right")
        for xi, v in zip(x, right):
            dot(ax, xi, v, BLUE)
        ax.set_xticks(x, ["%g%%" % (100 * r["top_share"]) for r in lv])
        ax.set_xlabel("signals kept: the model's most confident share")
        ax.set_ylim(40, 100)
        ax.set_title("Which way is the next %s move" % ("medium" if name == "d6" else "short"))
        reference(ax, 50, "coin flip")
        ax.annotate("%.0f%%" % right[-1], (x[-1], right[-1]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
        ax.annotate("%.0f%%" % need[-1], (x[-1], need[-1]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
    axes[0][0].set_ylabel("share of signals, %")
    axes[0][0].legend(loc="upper left", fontsize=8)
    save(fig, os.path.join(out, "seconds_confidence.png"))


def fig_reversal(summary, out):
    """Fading an extreme move: result after fees by how extreme the move was, design years against test years."""
    g = summary.get("reversal_grid")
    if not g:
        return
    rows = g["by_size"]
    fig, ax = new(8.0, 4.3 if not SLIDES else 5.0)
    title(ax, "Fading a move of 1 to 8 hours: result per trade after fees, by how extreme the move was",
          "Fading an extreme move, after fees")
    x = np.arange(len(rows))
    a = [r["design_net"] for r in rows]
    b = [r["test_net"] for r in rows]
    ax.set_xticks(x, ["%g" % r["z"] for r in rows])
    ax.set_xlabel("size of the move, in standard deviations of the last 30 days")
    ax.set_ylabel("bps per trade after the 10 bps fee")
    ax.set_xlim(-0.6, len(rows) - 0.4)
    lo, hi = min(a + b), max(a + b)
    ax.set_ylim(lo - 6, hi + 10)
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color=MUTED, lw=0.9, zorder=1)
    ax.plot([], [], color=BLUE, lw=6, solid_capstyle="butt", label="2020-2022: settings were chosen here")
    ax.plot([], [], color=ORANGE, lw=6, solid_capstyle="butt", label="2023-2026: not seen when choosing")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    bars(ax, x - 0.17, a, BLUE, thickness_px=16)
    bars(ax, x + 0.17, b, ORANGE, thickness_px=16)
    for xi, v in zip(x + 0.17, b):
        ax.annotate("%+.0f" % v, (xi, v), xytext=(0, 5 if v >= 0 else -11), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    save(fig, os.path.join(out, "reversal.png"), tight=False)


SCALE_NAME = {1: "1 min", 5: "5 min", 15: "15 min", 60: "1 hour", 240: "4 hours"}


def fig_scales(summary, out):
    """What the fee asks for at each bar size, and what the model's best signals reach."""
    pb, pm = summary.get("playbook"), summary.get("playbook_model")
    if not pb or not pm:
        return
    scales = [int(k) for k in pb["scales"]]
    need, got = [], []
    for sc in scales:
        row = next((r for r in pb["score_card"] if r["scale"] == sc and r["setup"].startswith("every bar") and r["larger_trend"] == "any"
                    and r["period"] == "test"), None)
        need.append(100 * row["barrier_right_needed"] if row else np.nan)
        lv = pm["scales"].get(str(sc), {}).get("barrier_policy", [])
        top = next((r for r in lv if r["top"] == 0.02 and "right" in r["all"]), None)
        got.append(100 * top["all"]["right"] if top else np.nan)
    fig, ax = new(7.6, 4.3 if not SLIDES else 5.0)
    title(ax, "Right often enough to pay the fee? It depends on the size of the bar")
    x = np.arange(len(scales))
    ax.plot(x, need, color=ORANGE, label="needed to pay the 10 bps fee")
    ok = np.isfinite(got)
    ax.plot(x[ok], np.asarray(got)[ok], color=BLUE, label="model's most confident 2% of bars, 2023-2026")
    for xi, v in zip(x, need):
        dot(ax, xi, v, ORANGE)
        ax.annotate("%.0f%%" % v, (xi, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    for xi, v in zip(x[ok], np.asarray(got)[ok]):
        dot(ax, xi, v, BLUE)
        ax.annotate("%.0f%%" % v, (xi, v), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [SCALE_NAME.get(sc, str(sc)) for sc in scales])
    ax.set_xlabel("size of the bar" if SLIDES else "size of the bar; target and stop are three units away (one unit = the bar's own volatility)")
    ax.set_ylabel("trades that reach the target before the stop, %")
    ax.set_ylim(40, 95)
    ax.set_xlim(-0.4, len(scales) - 0.6)
    ax.grid(axis="x", visible=False)
    ax.axhline(50, color=MUTED, lw=0.9, zorder=1)
    ax.annotate("coin flip", (0.01, 50), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", fontsize=7.5, color=MUTED)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, os.path.join(out, "playbook_scales.png"))


def fig_setups_by_scale(summary, out):
    """The same named setups on every bar size: result per trade after fees."""
    pb = summary.get("playbook")
    if not pb:
        return
    scales = [int(k) for k in pb["scales"]]
    pick = [("thrust", "A thrust of 3 units"), ("fast break", "Fast break of the 50-bar high"), ("pullback", "Pullback that held and turns"),
            ("firm break", "Firm break, not one bar")]
    fig, ax = new(7.8, 4.4 if not SLIDES else 5.1)
    title(ax, "The same setups on five bar sizes: result per trade after the fee, 2023-2026")
    x = np.arange(len(scales))

    def series(prefix):
        out_ = []
        for sc in scales:
            r = next((r for r in pb["score_card"] if r["scale"] == sc and r["setup"].startswith(prefix) and r["larger_trend"] == "any"
                      and r["period"] == "test"), None)
            out_.append(r["net_bps"]["base"] if r else np.nan)
        return np.asarray(out_)

    base = series("every bar")
    ax.plot(x, base, color=MUTED, lw=1.2, ls=(0, (4, 3)), label="any bar (what the market gave)")
    for (prefix, label), color in zip(pick, SERIES[:4]):
        v = series(prefix)
        ok = np.isfinite(v)
        ax.plot(x[ok], v[ok], color=color, label=label)
        for xi, vi in zip(x[ok], v[ok]):
            dot(ax, xi, vi, color)
    ax.axhline(0, color=MUTED, lw=0.9, zorder=1)
    ax.set_xticks(x, [SCALE_NAME.get(sc, str(sc)) for sc in scales])
    ax.set_xlabel("size of the bar; long and short together, stop 2 units, leave when the move weakens")
    ax.set_ylabel("bps per trade after the 10 bps fee")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, os.path.join(out, "setups_by_scale.png"))


def fig_reversal_trend(summary, out):
    """The fade of an extreme move, with and against the larger trend, instrument by instrument."""
    ra = summary.get("reversal_assets")
    if not ra or "5" not in ra["levels"]:
        return
    lv = ra["levels"]["5"]
    names = [k for k in lv if k != "pooled" and "net_bps" in lv[k].get("with_the_larger_trend", {})]
    names = sorted(names, key=lambda k: -lv[k]["with_the_larger_trend"]["net_bps"])
    rows = (["pooled"] if "pooled" in lv else []) + names
    fig, ax = new(7.6, 0.36 * len(rows) + 1.9 if not SLIDES else 0.42 * len(rows) + 2.0)
    title(ax, "Fading a 5-sd move of 2 to 8 hours, with and against the 30-day trend")
    y = np.arange(len(rows))[::-1]
    for yi, k in zip(y, rows):
        w, a = lv[k]["with_the_larger_trend"], lv[k]["against_the_larger_trend"]
        ax.plot([a.get("net_bps", np.nan), w["net_bps"]], [yi, yi], color=GRID, lw=2.0, zorder=1)
        dot(ax, a.get("net_bps", np.nan), yi, ORANGE)
        dot(ax, w["net_bps"], yi, BLUE)
        ax.annotate("%+.0f" % w["net_bps"], (w["net_bps"], yi), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.plot([], [], color=BLUE, marker="o", ls="", label="with the larger trend")
    ax.plot([], [], color=ORANGE, marker="o", ls="", label="against it")
    ax.set_yticks(y, ["all %d together" % len(names) if k == "pooled" else k for k in rows])
    ax.axvline(0, color=MUTED, lw=0.9, zorder=1)
    ax.set_xlabel("bps per trade after the 10 bps fee, 2022-2026")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, os.path.join(out, "reversal_trend.png"))


def fig_four_hours(summary, out):
    """The model's top 5% of 4-hour bars, all instruments: result per trade after the fee, by test year and by instrument."""
    pa = summary.get("playbook_all")
    row = next((r for r in pa["scales"]["240"]["levels"] if r["top"] == 0.05), None) if pa else None
    if not row:
        return
    years = sorted(row["by_year"])
    coins = sorted(row["by_instrument"], key=lambda k: -row["by_instrument"][k]["net_bps"])
    top = max(v["net_bps"] for v in list(row["by_year"].values()) + list(row["by_instrument"].values()))
    fig, axes = panels(1, 2, figsize=(7.6, 4.3 if not SLIDES else 5.0), gridspec_kw={"width_ratios": [1, 2.5]}, sharey=True)
    todo = []
    for ax, keys, src, name in ((axes[0], years, row["by_year"], "By test year"), (axes[1], coins, row["by_instrument"], "By coin")):
        vals = [src[k]["net_bps"] for k in keys]
        x = np.arange(len(keys))
        ax.set_title(name)
        ax.set_xticks(x, keys)
        ax.tick_params(axis="x", labelsize=8 if len(keys) <= 4 else 7)
        ax.set_xlim(-0.6, len(keys) - 0.4)
        ax.set_ylim(0, 1.15 * top)
        ax.axhline(0, color=INK, lw=0.8, zorder=2)
        ax.grid(axis="x", visible=False)
        todo.append((ax, x, vals))
    axes[0].set_ylabel("bps per trade after the 10 bps fee")
    fig.tight_layout()
    for ax, x, vals in todo:
        bars(ax, x, vals, BLUE, thickness_px=22 if len(vals) <= 4 else 16)
        for xi, v in zip(x, vals):
            ax.annotate("%+.0f" % v, (xi, v), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    save(fig, os.path.join(out, "four_hours.png"), tight=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--scale", type=float, default=1.0, help="canvas scale; below 1 gives larger text for slides")
    ap.add_argument("--out", default=None, help="output folder (default: <results>/figures)")
    args = ap.parse_args()
    set_scale(args.scale)
    global SLIDES
    SLIDES = args.scale < 1
    summary = json.load(open(os.path.join(args.results, "summary.json")))
    out = args.out or os.path.join(args.results, "figures")
    os.makedirs(out, exist_ok=True)
    for fn in (fig_edge_vs_fee, fig_auc, fig_size_not_direction, fig_policies, fig_equity, fig_exits, fig_timeframes,
               fig_impulse, fig_intuition, fig_candle_gpt, fig_seconds_path, fig_seconds_bursts, fig_seconds_cues,
               fig_seconds_confidence, fig_reversal, fig_scales, fig_setups_by_scale, fig_reversal_trend, fig_four_hours):
        try:
            fn(summary, out)
            print("ok  ", fn.__name__)
        except KeyError as exc:
            print("skip", fn.__name__, "missing", exc)


if __name__ == "__main__":
    main()
