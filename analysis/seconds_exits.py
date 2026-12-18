"""Leave when the move weakens: the exit a discretionary trader describes, on 1-second data.

A fast move is followed with a market order one second after it starts. The position is closed when the
move stops looking like a trend, in one of three readings of "weakens":

line     a straight line is fitted to the move since ten seconds before the entry; out when price falls k
         residual standard deviations below it (a trend that was straight is no longer straight)
bend     out when the most recent stretch made less than a share f of the progress an average stretch of the
         move made; the stretch is a quarter of the holding time and at least w seconds (the move bends over)
pushes   around a short moving average: out when a push away from the average is smaller than g times the
         push before it, or price closes half a unit of volatility through the average
average  for comparison: out when price crosses the 20-minute average (the minute-level rule)

Every position also has a fixed stop (in units of volatility) that works second by second, and a four-hour
limit. Entries: every start of a fast move; only those with the 24-hour trend; only compressed ranges that
break; and, when predictions of ``analysis.seconds_model`` are given, only the starts the model scored highest.

    python -m analysis.seconds_exits --dir results/local/sec --pred results/local/sec/pred.parquet --out results/seconds_exits.json
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd
from numba import njit, prange

FEE_BPS = 10.0
LOW_FEE_BPS = 6.0          # what a round trip costs with a limit-order exit or a higher fee tier
LEVERAGE = 10
CAP = 14_400
LEAD = 10


@njit(parallel=True, cache=True)
def run_exits(p, po, ph, pl, ma, start, side, stop, unit, rule, a, b):
    """One trade per row: enter at the open of second start[i]. Returns the result in bps before fees, the seconds
    held and the reason (1 rule, 3 fixed stop, 4 time limit)."""
    m = start.size
    gross = np.empty(m, np.float64)
    held = np.empty(m, np.int32)
    why = np.empty(m, np.int8)
    for i in prange(m):
        s = start[i]
        sd = side[i]
        e = po[s]
        s0 = s - LEAD
        y0 = p[s0]
        n = 0.0
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        sxy = 0.0
        syy = 0.0
        for j in range(s0, s):                           # the move so far belongs to the line
            x = float(j - s0)
            y = sd * (p[j] - y0)
            n += 1.0
            sx += x
            sy += y
            sxx += x * x
            sxy += x * y
            syy += y * y
        above = sd * (p[s - 1] - ma[s - 1]) > 0
        cur = 0.0
        prev = -1.0
        res = 0.0
        reason = 4
        t = CAP
        for j in range(s, s + CAP):
            if (sd > 0 and pl[j] <= e - stop[i]) or (sd < 0 and ph[j] >= e + stop[i]):
                res = -stop[i]
                reason = 3
                t = j - s
                break
            age = j - s
            x = float(j - s0)
            y = sd * (p[j] - y0)
            out = False
            if rule == 0:
                n += 1.0
                sx += x
                sy += y
                sxx += x * x
                sxy += x * y
                syy += y * y
                den = n * sxx - sx * sx
                if age >= 5 and den > 0:
                    slope = (n * sxy - sx * sy) / den
                    icpt = (sy - slope * sx) / n
                    sse = syy - icpt * sy - slope * sxy
                    sdev = math.sqrt(max(sse / (n - 2.0), 0.0625))
                    out = y < icpt + slope * x - a * sdev
            elif rule == 1:
                w = int(max(b, age / 4.0))
                if age >= b:
                    recent = sd * (p[j] - p[j - w])
                    avg = y * w / x
                    out = recent < a * avg or y <= 0.0 and age >= 2 * b
            elif rule == 2:
                d = sd * (p[j] - ma[j])
                if d > 0:
                    above = True
                    if d > cur:
                        cur = d
                else:
                    if above:
                        if prev > 0 and cur < a * prev:
                            out = True
                        prev = cur
                        cur = 0.0
                    above = False
                    if d < -0.5 * unit[i]:
                        out = True
            else:
                out = age >= 5 and sd * (p[j] - ma[j]) < 0
            if out:
                res = sd * (po[j + 1] - e)
                reason = 1
                t = age + 1
                break
        if reason == 4:
            res = sd * (p[s + CAP - 1] - e)
        gross[i] = res
        held[i] = t
        why[i] = reason
    return gross, held, why


def one_at_a_time(start, held):
    keep, free = [], -1
    for i in np.argsort(start, kind="stable"):
        if start[i] >= free:
            keep.append(i)
            free = start[i] + held[i] + 1
    return np.asarray(keep, dtype=np.int64)


def describe(gross, held, why, day, days):
    n = len(gross)
    if n < 20:
        return dict(trades=int(n))
    net = gross - FEE_BPS
    eq = np.concatenate([[0.0], np.cumsum(net)])
    dd = float((np.maximum.accumulate(eq) - eq).max())
    big = gross >= 30
    small = (gross > 0) & ~big
    flat = (gross <= 0) & (gross > -5)
    lost = gross <= -5
    s = pd.DataFrame({"v": net, "g": day}).groupby("g")["v"].agg(["sum", "count"])
    se = math.sqrt(len(s) / max(len(s) - 1, 1) * float(((s["sum"] - net.mean() * s["count"]) ** 2).sum())) / n
    streak = best = 0
    for v in net:
        streak = streak + 1 if v <= 0 else 0
        best = max(best, streak)
    return dict(trades=int(n), per_day=round(n / days, 1),
                large_wins=round(float(big.mean()), 4), large_win_bps=round(float(gross[big].mean()), 1) if big.any() else None,
                small_wins=round(float(small.mean()), 4), small_win_bps=round(float(gross[small].mean()), 1) if small.any() else None,
                flat_exits=round(float(flat.mean()), 4), flat_bps=round(float(gross[flat].mean()), 1) if flat.any() else None,
                losses=round(float(lost.mean()), 4), loss_bps=round(float(gross[lost].mean()), 1) if lost.any() else None,
                win_before_fee=round(float((gross > 0).mean()), 4), win_after_fee=round(float((net > 0).mean()), 4),
                gross_bps=round(float(gross.mean()), 2), net_bps=round(float(net.mean()), 2),
                net_bps_low_fee=round(float(gross.mean() - LOW_FEE_BPS), 2), t_net=round(float(net.mean() / se), 1) if se > 0 else None,
                seconds_held_median=int(np.median(held)), by_rule=round(float((why == 1).mean()), 3),
                by_stop=round(float((why == 3).mean()), 3), margin_return_pct=round(float(net.sum()) * LEVERAGE / 100, 0),
                margin_drawdown_pct=round(dd * LEVERAGE / 100, 0), longest_losing_streak=int(best))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pred", default="", help="test predictions of analysis.seconds_model (parquet)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    info = json.load(open(os.path.join(args.dir, "info.json")))
    names = info["features"]
    meta = pd.read_parquet(os.path.join(args.dir, "meta.parquet"))
    F0 = np.load(os.path.join(args.dir, "F0.npy"), mmap_mode="r")
    F1 = np.load(os.path.join(args.dir, "F1.npy"), mmap_mode="r")
    po, ph, pl = (np.load(os.path.join(args.dir, k + ".npy")) for k in ("po", "ph", "pl"))
    n = po.size
    # closes are not stored; the next open is the close for all practical purposes at one second
    p = np.empty(n)
    p[:-1] = po[1:]
    p[-1] = po[-1]
    cp = np.cumsum(p - p[0])

    def sma(w):
        out = np.empty(n)
        out[w:] = (cp[w:] - cp[:-w]) / w + p[0]
        out[:w] = p[:w]
        return out

    rows = np.flatnonzero((meta["thr_age"].to_numpy() == 0) & (meta["idx"].to_numpy() + 1 + CAP + 2 < n))
    idx = meta["idx"].to_numpy()[rows]
    ts = meta["ts"].to_numpy()[rows]
    unit = meta["unit"].to_numpy()[rows].astype(np.float64)
    up = np.asarray(F0[rows, names.index("thr_move")]) > 0
    side = np.where(up, 1.0, -1.0)
    X = np.where(up[:, None], np.asarray(F0[rows])[:, :len(names)], np.asarray(F1[rows])[:, :len(names)])
    day = ts // 86_400_000
    start = idx + 1
    days_all = len(np.unique(day))

    entries = {"every fast move": np.ones(len(rows), dtype=bool),
               "with the 24-hour trend": X[:, names.index("z_86400")] > 0,
               "compressed range that breaks": (X[:, names.index("width_1800")] <= np.quantile(X[:, names.index("width_1800")], 1 / 3))
               & (X[:, names.index("brk_up_900")] > 0)}
    test = np.ones(len(rows), dtype=bool)
    if args.pred:
        pred = pd.read_parquet(args.pred)
        pred = pred[pred["thr_age"] == 0].drop_duplicates("ts").set_index("ts")
        got = pd.Series(ts).isin(pred.index).to_numpy()
        test = got
        for name in ("t6", "d6", "d3"):
            if name + "_long" not in pred:
                continue
            sc = np.full(len(rows), np.nan)
            pr = pred.reindex(ts[got])
            sc[got] = np.where(up[got], pr[name + "_long"].to_numpy(), pr[name + "_short"].to_numpy())
            for q in (0.9, 0.98):
                entries["model %s, top %d%% of starts (unseen days)" % (name, round(100 * (1 - q)))] = got & (sc >= np.nanquantile(sc, q))

    rules = [("average", 3, 0.0, 0.0, 1_200)]
    rules += [("line", 0, k, 0.0, 60) for k in (1.0, 2.0, 3.0)]
    rules += [("bend", 1, f, w, 60) for f in (0.0, 0.25, 0.5) for w in (5.0, 15.0, 60.0)]
    rules += [("pushes", 2, g, 0.0, w) for g in (0.5, 0.8) for w in (20, 60, 300)]
    report = {"fee_bps": FEE_BPS, "low_fee_bps": LOW_FEE_BPS, "days": int(days_all), "fast_moves": int(len(rows)), "results": []}
    mas = {w: sma(w) for w in sorted({r[4] for r in rules})}
    for rname, rule, a, b, w in rules:
        for stop_k in (2.0, 4.0):
            gross, held, why = run_exits(p, po, ph, pl, mas[w], start, side, stop_k * unit, unit, rule, a, b)
            for ename, mask in entries.items():
                scope = mask if "model" in ename else mask
                k = np.flatnonzero(scope)
                k = k[one_at_a_time(start[k], held[k])]
                dcount = len(np.unique(day[test])) if "model" in ename else days_all
                report["results"].append(dict(entry=ename, exit=rname, a=a, b=b, average_s=w, stop_units=stop_k,
                                              **describe(gross[k], held[k], why[k], day[k], dcount)))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)

    res = [r for r in report["results"] if r.get("trades", 0) >= 20]
    print("%d settings; positive after the %.0f bps fee: %d; positive at %.0f bps: %d; best net %.2f, median net %.2f" % (
        len(res), FEE_BPS, sum(r["net_bps"] > 0 for r in res), LOW_FEE_BPS, sum(r["net_bps_low_fee"] > 0 for r in res),
        max(r["net_bps"] for r in res), float(np.median([r["net_bps"] for r in res]))))
    for ename in entries:
        sub = sorted([r for r in res if r["entry"] == ename], key=lambda r: -r["net_bps"])
        print("\n%s" % ename)
        for r in sub[:4]:
            print("   %-7s a=%.2f b=%2.0f avg=%4ds stop=%.0f: %5d trades (%.1f/day) | large wins %4.1f%% (%+.0f), small %4.1f%%, flat %4.1f%%, losses %4.1f%% (%+.0f) | %+.2f before, %+.2f after fees, held %ds, drawdown %.0f%% of margin" % (
                r["exit"], r["a"], r["b"], r["average_s"], r["stop_units"], r["trades"], r["per_day"], 100 * r["large_wins"], r["large_win_bps"] or 0,
                100 * r["small_wins"], 100 * r["flat_exits"], 100 * r["losses"], r["loss_bps"] or 0, r["gross_bps"], r["net_bps"],
                r["seconds_held_median"], r["margin_drawdown_pct"]))


if __name__ == "__main__":
    main()
