"""Counting, without a model: when a fast move starts, which of the usual cues say it will go on?

Every episode of ``analysis.seconds_features`` (price moves three standard deviations within 3 to 10 seconds
after a calm spell) is followed in its own direction with a market order one second later. For each cue a
discretionary trader would look at, the episodes are split into thirds (or yes / no) and the script counts
how often the move went on before it came back, and what it paid before fees.

No fitting is involved, so all days are used. The cues are read in the direction of the move: for a move
down, "above the 15-minute high" means below the 15-minute low.

    python -m analysis.seconds_cues --dir results/local/sec --out results/seconds_cues.json
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

FEE_BPS = 10.0
TARGETS = ("d3", "d6", "d12", "t6", "t12")
# name: (feature, kind, what the cue means)
CUES = {
    "compression_15m": ("width_900", "thirds", "15-minute range, in units of volatility (low = compressed)"),
    "compression_30m": ("width_1800", "thirds", "30-minute range (low = compressed)"),
    "quiet_hour": ("vr_4h", "thirds", "volatility of the last hour against the last four (low = quiet before the move)"),
    "back_and_forth": ("flips_20_30m", "thirds", "side changes around the 20-minute average in 30 minutes (high = fight)"),
    "straight_15m": ("er_900", "thirds", "how straight the last 15 minutes were, in the move's direction"),
    "breaks_15m_range": ("brk_up_900", "sign", "beyond the 15-minute high/low that stood ten seconds ago"),
    "breaks_1h_range": ("brk_up_3600", "sign", "beyond the 1-hour high/low"),
    "breaks_4h_range": ("brk_up_14400", "sign", "beyond the 4-hour high/low"),
    "same_way_as_last_30m": ("z_1800", "sign", "the last 30 minutes went the same way (no = the move is a turn)"),
    "with_4h_trend": ("z_14400", "sign", "the last 4 hours went the same way"),
    "with_24h_trend": ("z_86400", "sign", "the last 24 hours went the same way"),
    "side_of_20m_average": ("dma_20", "sign", "already on the move's side of the 20-minute average"),
    "volume_10s": ("vol_10", "thirds", "volume of the last 10 seconds against the last hour"),
    "volume_one_sided": ("imb_10", "thirds", "share of the last 10 seconds' volume that went the move's way"),
    "size_of_move": ("thr_move", "thirds", "size of the move so far, in units of volatility"),
    "steady_10s": ("er_10", "thirds", "how straight the last 10 seconds were"),
    "steady_30s": ("er_30", "thirds", "how straight the last 30 seconds were"),
    "run_of_seconds": ("run_1s", "thirds", "consecutive seconds in the move's direction"),
    "third_move_or_later": ("thr_count_30m", "thirds", "number of fast moves in the last 30 minutes"),
}


def stats(res, day):
    n = len(res)
    if n < 30:
        return dict(n=int(n))
    s = pd.DataFrame({"v": res, "g": day}).groupby("g")["v"].agg(["sum", "count"])
    mean = float(res.mean())
    se = math.sqrt(len(s) / (len(s) - 1) * float(((s["sum"] - mean * s["count"]) ** 2).sum())) / n
    return dict(n=int(n), right=round(float((res > 0).mean()), 4), gross_bps=round(mean, 2), t=round(mean / se, 1) if se > 0 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    info = json.load(open(os.path.join(args.dir, "info.json")))
    names = info["features"]
    meta = pd.read_parquet(os.path.join(args.dir, "meta.parquet"))
    out = np.load(os.path.join(args.dir, "outcomes.npz"))
    F0 = np.load(os.path.join(args.dir, "F0.npy"), mmap_mode="r")
    F1 = np.load(os.path.join(args.dir, "F1.npy"), mmap_mode="r")
    report = {"days": int(meta["ts"].floordiv(86_400_000).nunique()), "fee_bps": FEE_BPS, "by_second": {}, "cues": {}}

    age = meta["thr_age"].to_numpy()
    day = (meta["ts"].to_numpy() // 86_400_000)
    unit = meta["unit"].to_numpy()
    col = names.index("thr_move")
    for a in (0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30):
        rows = np.flatnonzero(age == a)
        up = np.asarray(F0[rows, col]) > 0
        report["by_second"][str(a)] = {t: stats(np.where(up, out[t + "_long_1"][rows], out[t + "_short_1"][rows]), day[rows]) for t in TARGETS}

    rows = np.flatnonzero(age == 0)
    up = np.asarray(F0[rows, col]) > 0
    X = np.where(up[:, None], np.asarray(F0[rows]), np.asarray(F1[rows]))[:, :len(names)]
    res = {t: np.where(up, out[t + "_long_1"][rows], out[t + "_short_1"][rows]) for t in TARGETS}
    report["episodes"] = int(len(rows))
    report["per_day"] = round(len(rows) / report["days"], 1)
    report["unit_bps_median"] = round(float(np.median(unit[rows])), 2)
    report["all"] = {t: stats(res[t], day[rows]) for t in TARGETS}
    for cue, (feat, kind, text) in CUES.items():
        v = X[:, names.index(feat)]
        if kind == "sign":
            groups = {"yes": v > 0, "no": v <= 0}
        else:
            lo, hi = np.quantile(v, [1 / 3, 2 / 3])
            groups = {"low": v <= lo, "middle": (v > lo) & (v <= hi), "high": v > hi}
        report["cues"][cue] = {"meaning": text, "groups": {g: {t: stats(res[t][m], day[rows][m]) for t in TARGETS} for g, m in groups.items()}}

    # the picture a trader describes, all at once: a fight inside a compressed range, then a one-sided break of it
    w = X[:, names.index("width_1800")]
    f = X[:, names.index("flips_20_30m")]
    setups = {
        "compressed, then breaks the 15-minute range": (w <= np.quantile(w, 1 / 3)) & (X[:, names.index("brk_up_900")] > 0),
        "compressed fight, then breaks the 1-hour range on one-sided volume": (
            (w <= np.quantile(w, 1 / 3)) & (f >= np.quantile(f, 2 / 3)) & (X[:, names.index("brk_up_3600")] > 0)
            & (X[:, names.index("imb_10")] >= np.quantile(X[:, names.index("imb_10")], 2 / 3))),
        "turn against the last 30 minutes, steady, large": (
            (X[:, names.index("z_1800")] <= 0) & (X[:, names.index("er_10")] >= np.quantile(X[:, names.index("er_10")], 2 / 3))
            & (X[:, names.index("thr_move")] >= np.quantile(X[:, names.index("thr_move")], 2 / 3))),
        "with the 4-hour and 24-hour trend, breaks the 1-hour range": (
            (X[:, names.index("z_14400")] > 0) & (X[:, names.index("z_86400")] > 0) & (X[:, names.index("brk_up_3600")] > 0)),
    }
    report["setups"] = {k: {t: stats(res[t][m], day[rows][m]) for t in TARGETS} for k, m in setups.items()}

    # inside the next seconds, in tenths: what the price has already done by the time an order goes in
    p100_path = os.path.join(args.dir, "p100.npy")
    if os.path.exists(p100_path):
        p100 = np.load(p100_path, mmap_mode="r")
        base = meta["idx"].to_numpy()[rows] * 10 + 9                 # last tenth of the second in which the move was seen
        ref = np.log(np.asarray(p100[base], dtype=np.float64))
        way = np.where(up, 1.0, -1.0)
        report["cost_of_waiting_tenths"] = []
        for k in (1, 2, 3, 5, 7, 10, 15, 20, 30, 50):
            gave = way * 1e4 * (np.log(np.asarray(p100[base + k], dtype=np.float64)) - ref)
            report["cost_of_waiting_tenths"].append(dict(
                seconds=k / 10.0, mean_bps=round(float(gave.mean()), 3), median_bps=round(float(np.median(gave)), 3),
                worst_tenth_bps=round(float(np.quantile(gave, 0.9)), 2), went_on_share=round(float((gave > 0).mean()), 4),
                came_back_share=round(float((gave < 0).mean()), 4)))

    need = {t: round((info["targets"][t]["stop"] * report["unit_bps_median"] + FEE_BPS)
                     / ((info["targets"][t]["target"] + info["targets"][t]["stop"]) * report["unit_bps_median"]), 3) for t in TARGETS}
    report["right_needed_after_fee_at_median_volatility"] = need
    with open(args.out, "w") as fjson:
        json.dump(report, fjson, indent=1)

    print("%d fast moves in %d days (%.0f a day); following all of them:" % (report["episodes"], report["days"], report["per_day"]))
    for t in TARGETS:
        a = report["all"][t]
        print("   %-3s right %.1f%% (needs %.1f%%), %+.2f bps before fees (t %s)" % (t, 100 * a["right"], 100 * need[t], a["gross_bps"], a["t"]))
    for c in report.get("cost_of_waiting_tenths", []):
        print("   order %.1f s after the move is seen: price already %+.3f bps further on average (median %+.3f, worst tenth %+.2f)" % (
            c["seconds"], c["mean_bps"], c["median_bps"], c["worst_tenth_bps"]))
    print("\ncue                          group    n      d6 right  d6 bps   t6 right  t6 bps   d12 right d12 bps")
    for cue, c in report["cues"].items():
        for g, r in c["groups"].items():
            if r["d6"].get("n", 0) >= 30:
                print("%-28s %-7s %6d   %5.1f%%  %+6.2f    %5.1f%%  %+6.2f    %5.1f%%  %+6.2f" % (
                    cue, g, r["d6"]["n"], 100 * r["d6"]["right"], r["d6"]["gross_bps"], 100 * r["t6"]["right"], r["t6"]["gross_bps"],
                    100 * r["d12"]["right"], r["d12"]["gross_bps"]))
    print()
    for k, r in report["setups"].items():
        if r["d6"].get("n", 0) >= 30:
            print("%-70s n %5d  d6 %.1f%% %+.2f (t %s)  t6 %.1f%% %+.2f  d12 %.1f%% %+.2f" % (
                k, r["d6"]["n"], 100 * r["d6"]["right"], r["d6"]["gross_bps"], r["d6"]["t"], 100 * r["t6"]["right"], r["t6"]["gross_bps"],
                100 * r["d12"]["right"], r["d12"]["gross_bps"]))


if __name__ == "__main__":
    main()
