"""One playbook on every time scale: the trader's setups as scale-free features, counted and then modelled.

The setups a discretionary trader looks for (three kinds of trend, a change of trend, a firm break that is not
fast, a pullback that holds and turns, a run that goes on, a thrust, the bounce after a violent move, the edge
of a range) do not depend on the size of the bar. They are written once, in units of the bar's own volatility,
and evaluated on bars of 1, 5, 15, 60 and 240 minutes. What does depend on the scale is the fee: 10 bps is
two units of a 1-minute bar and a tenth of a unit of a 4-hour bar.

Stage 1 (this module): bars, features (market as is, and mirrored for the short side), outcomes of a managed
trade (leave when the move weakens, stop when wrong) and of a symmetric barrier, and a score card of the
named setups by scale, by the larger trend and by period. Stage 2 is ``analysis.playbook_model``.

    python -m analysis.playbook --raw 'data/raw/*.csv.gz' --out results/playbook.json --save results/local/playbook
"""
import argparse
import gc
import json
import math
import os

import numpy as np
import pandas as pd
from numba import njit

from analysis.build_local import read_raw
from btcx.indicators import regularize, resample
from btcx.setups import ER, MAS, MOM, RNG, bars_since_max, features, rmax, rmean, rmin, rsum, shift, unit_of      # noqa: F401

FEE_BPS = 10.0
SCALES = (1, 5, 15, 60, 240)
MODEL_SCALES = (5, 15, 60, 240)
EXITS = {"tight": (1.5, 2.0), "base": (2.0, 3.0), "wide": (3.0, 4.0)}      # stop and trail, in units
CAP = 100                                                                  # bars
BARRIER = 3.0
WARMUP = 220
TEST_FROM = pd.Timestamp("2023-01-01").value // 10 ** 6


@njit(cache=True)
def managed(o, h, l, c, u, stop_k, trail_k, cap):
    """Buy at the next open; stop when wrong (stop_k units below the entry); leave when the move weakens (a close
    trail_k units below the best close since the entry); never longer than cap bars. Result in bps, bars held."""
    n = len(c)
    res = np.full(n, np.nan)
    held = np.zeros(n, np.int32)
    for i in range(n - cap - 2):
        e = o[i + 1]
        un = u[i]
        if not un > 0:
            continue
        stop = e - stop_k * un
        peak = e
        end = i + cap
        j = i + 1
        r = np.nan
        while j <= end:
            if o[j] <= stop:
                r = o[j] - e
                break
            if l[j] <= stop:
                r = stop - e
                break
            if c[j] > peak:
                peak = c[j]
            if c[j] <= peak - trail_k * un:
                r = c[j] - e
                break
            j += 1
        if np.isnan(r):
            j = end
            r = c[end] - e
        res[i] = r
        held[i] = j - i
    return res, held


@njit(cache=True)
def barrier(o, h, l, c, u, k, cap):
    """+1 if the price is k units above the entry before it is k units below, -1 the other way, 0 if neither within cap bars.
    Both in one bar counts as -1. Also the result in bps (at the barrier, or at the close of the last bar)."""
    n = len(c)
    out = np.zeros(n, np.int8)
    res = np.full(n, np.nan)
    held = np.full(n, cap, np.int32)
    for i in range(n - cap - 2):
        e = o[i + 1]
        un = u[i]
        if not un > 0:
            continue
        up, dn = e + k * un, e - k * un
        res[i] = c[i + cap] - e
        for j in range(i + 1, i + 1 + cap):
            if l[j] <= dn:
                out[i] = -1
                res[i] = -k * un
                held[i] = j - i
                break
            if h[j] >= up:
                out[i] = 1
                res[i] = k * un
                held[i] = j - i
                break
    return out, res, held


def setups(F):
    """The named setups, long side (the short side is the same on the mirrored market). Boolean arrays."""
    f = F
    trend_up = (f["m50"] >= 1.0) & (f["er50"] >= 0.15)
    fresh_hi50 = f["brk50"] > 0
    s = {
        "every bar (baseline)": np.ones(len(f["m1"]), dtype=bool),
        "thrust: the last bar is 3 units or more": f["m1"] >= 3.0,
        "fast break of the 50-bar high": fresh_hi50 & (f["m1"] >= 3.0),
        "firm break of the 50-bar high (not one bar)": fresh_hi50 & (f["m1"] < 3.0) & (f["one_bar10"] < 0.35) & (f["er10"] >= 0.4),
        "pullback in a rise that held and turns up": trend_up & (f["below_hi20"] >= 2.0) & (f["below_hi20"] <= 8.0) & (f["agelo5"] >= 0.4)
                                                     & (f["m1"] >= 0.5) & (f["brk20"] <= 0),
        "run that goes on (rise, above the average, new push)": (f["m20"] >= 2.0) & (f["er20"] >= 0.4) & (f["ma10"] > 0) & (f["m1"] > 0.5)
                                                                & (f["brk5"] > 0),
        "change of trend: after a fall, breaks the 20-bar high": (f["m100"] <= -1.5) & (f["brk20"] > 0) & (f["slope10"] > 0),
        "bounce after a violent fall (3 units over 10, 20 or 50 bars)": (f["m10"] <= -3.0) | (f["m20"] <= -3.0) | (f["m50"] <= -3.0),
        "bottom of a flat range": (np.abs(f["er100"]) < 0.1) & (f["pos100"] <= -0.8) & (f["wid100"] < 4.0),
    }
    return s


def cluster_stats(r, day, fee):
    n = len(r)
    if n < 30:
        return dict(n=int(n))
    net = r - fee
    mean = float(net.mean())
    sums = pd.Series(net - mean).groupby(day).sum().to_numpy()
    se = math.sqrt(float((sums ** 2).sum())) / n
    return dict(n=int(n), gross_bps=round(float(r.mean()), 2), net_bps=round(mean, 2), t_net=round(mean / se, 2) if se > 0 else 0.0,
                right=round(float((r > 0).mean()), 4), beats_fee=round(float((net > 0).mean()), 4))


def load(raw):
    """Exchange candles (csv) or minute bars rebuilt from ticks (npz with minute, open, high, low, close, buy, sell)."""
    if raw.endswith(".npz"):
        z = np.load(raw)
        df = pd.DataFrame({"ts": z["minute"].astype(np.int64) * 60_000, "open": z["open"], "high": z["high"], "low": z["low"], "close": z["close"],
                           "buy": z["buy"].astype(np.float64), "sell": z["sell"].astype(np.float64)})
        grid = np.arange(df["ts"].iloc[0], df["ts"].iloc[-1] + 60_000, 60_000, dtype=np.int64)
        out = df.set_index("ts").reindex(grid)
        filled = out["close"].isna().to_numpy()
        out["close"] = out["close"].ffill()
        for col in ("open", "high", "low"):
            out[col] = out[col].fillna(out["close"])
        out[["buy", "sell"]] = out[["buy", "sell"]].fillna(0.0)
        out["vol"] = out["buy"] + out["sell"]
        out["filled"] = filled.astype("int8")
        out.index.name = "ts"
        return out.reset_index()
    return regularize(read_raw(raw))


def resample_any(df, minutes):
    if "buy" not in df:
        return resample(df, minutes) if minutes > 1 else df
    if minutes == 1:
        return df
    step = minutes * 60_000
    g = df.groupby(df["ts"].to_numpy() // step, sort=True)
    out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), vol=("vol", "sum"),
                buy=("buy", "sum"), sell=("sell", "sum"), n=("ts", "size"))
    out.insert(0, "ts", out.index.to_numpy().astype("int64") * step)
    return out[out["n"] == minutes].drop(columns="n").reset_index(drop=True)


def bars_of(base, scale):
    b = resample_any(base, scale)
    o, h, l, c = (1e4 * np.log(b[k].to_numpy()) for k in ("open", "high", "low", "close"))
    return dict(ts=b["ts"].to_numpy(), o=o, h=h, l=l, c=c, v=b["vol"].to_numpy(), u=unit_of(c), scale=scale,
                buy=b["buy"].to_numpy() if "buy" in b else None, sell=b["sell"].to_numpy() if "sell" in b else None)


def one_side(B, side):
    """Features and outcomes of one side; the short side is the long side of the mirrored market."""
    if side == "long":
        oo, hh, ll, cc, bb, ss = B["o"], B["h"], B["l"], B["c"], B["buy"], B["sell"]
    else:
        oo, hh, ll, cc, bb, ss = -B["o"], -B["l"], -B["h"], -B["c"], B["sell"], B["buy"]
    u = B["u"]
    F = features(oo, hh, ll, cc, B["v"], B["ts"], B["scale"], u, bb, ss)
    out = {}
    for ex, (sk, tk) in EXITS.items():
        out["res_" + ex], out["held_" + ex] = managed(oo, hh, ll, cc, u, sk, tk, CAP)
    out["bar"], out["res_bar"], out["held_bar"] = barrier(oo, hh, ll, cc, u, BARRIER, CAP)
    n = len(cc)
    for k in (1, 5, 20):
        fw = np.full(n, np.nan)
        fw[:-k - 1] = cc[k + 1:][: n - k - 1] - oo[1:][: n - k - 1]
        out["fwd%d" % k] = fw
    return F, out


def score_card(B, side, F, out):
    """Each named setup at this scale: first bar on which it appears, by the larger trend and by period."""
    ts, u, scale = B["ts"], B["u"], B["scale"]
    end = ts + scale * 60_000
    day = end // 86_400_000
    ok = np.arange(len(ts)) >= WARMUP
    rows = []
    big = F["m500"]
    state = np.where(big >= 0.5, "with the larger trend", np.where(big <= -0.5, "against the larger trend", "larger trend flat"))
    for name, mask in setups(F).items():
        mask = mask & ok & np.isfinite(out["res_base"])
        onset = mask & ~np.r_[False, mask[:-1]] if not name.startswith("every bar") else mask
        for st in ("any", "with the larger trend", "against the larger trend", "larger trend flat"):
            for period, pm in (("design", end < TEST_FROM), ("test", end >= TEST_FROM)):
                m = onset & pm & ((state == st) if st != "any" else True)
                if m.sum() < 30:
                    continue
                b = out["bar"][m]
                decided = (b != 0).sum()
                row = dict(scale=scale, setup=name, side=side, larger_trend=st, period=period, n=int(m.sum()),
                           unit_bps=round(float(np.median(u[m])), 1),
                           barrier_right=round(float((b == 1).sum() / max(decided, 1)), 4),
                           barrier_right_needed=round(float((BARRIER * np.median(u[m]) + FEE_BPS) / (2 * BARRIER * np.median(u[m]))), 4))
                for ex in EXITS:
                    row[ex] = cluster_stats(out["res_" + ex][m], day[m], FEE_BPS)
                    row[ex]["bars"] = round(float(out["held_" + ex][m].mean()), 1)
                fin = np.isfinite(out["fwd20"][m])
                row["fwd20"] = cluster_stats(out["fwd20"][m][fin], day[m][fin], FEE_BPS)
                rows.append(row)
    return rows


def merge_sides(rows):
    """Long and short pooled (a setup is the same thing mirrored): weighted by the number of trades."""
    out = {}
    for r in rows:
        key = (r["scale"], r["setup"], r["larger_trend"], r["period"])
        out.setdefault(key, []).append(r)
    merged = []
    for (scale, setup, st, period), rs in out.items():
        n = sum(r["n"] for r in rs)
        w = lambda f: sum(f(r) * r["n"] for r in rs) / n
        merged.append(dict(scale=scale, setup=setup, larger_trend=st, period=period, n=n, unit_bps=round(w(lambda r: r["unit_bps"]), 1),
                           barrier_right=round(w(lambda r: r["barrier_right"]), 4), barrier_right_needed=round(w(lambda r: r["barrier_right_needed"]), 4),
                           net_bps={ex: round(w(lambda r: r[ex].get("net_bps", 0.0)), 2) for ex in EXITS},
                           gross_bps={ex: round(w(lambda r: r[ex].get("gross_bps", 0.0)), 2) for ex in EXITS},
                           right={ex: round(w(lambda r: r[ex].get("right", 0.0)), 4) for ex in EXITS},
                           t_by_side={r["side"]: r["base"].get("t_net") for r in rs},
                           net_by_side={r["side"]: r["base"].get("net_bps") for r in rs},
                           fwd20_net=round(w(lambda r: r["fwd20"].get("net_bps", 0.0)), 2)))
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default=None, help="folder for the stacked features and outcomes of the model stage")
    ap.add_argument("--inst", default="BTC")
    ap.add_argument("--scales", default=",".join(str(x) for x in SCALES))
    ap.add_argument("--model-scales", default=",".join(str(x) for x in MODEL_SCALES))
    args = ap.parse_args(argv)
    scales = [int(x) for x in args.scales.split(",")]
    model_scales = [int(x) for x in args.model_scales.split(",")]
    base = load(args.raw)
    report = {"fee_bps": FEE_BPS, "first": str(pd.to_datetime(base["ts"].iloc[0], unit="ms")), "last": str(pd.to_datetime(base["ts"].iloc[-1], unit="ms")),
              "exits": {k: dict(stop_units=a, trail_units=b, cap_bars=CAP) for k, (a, b) in EXITS.items()}, "barrier_units": BARRIER,
              "scales": {}, "by_side": [], "score_card": []}
    if args.save:
        os.makedirs(args.save, exist_ok=True)
    for scale in scales:
        B = bars_of(base, scale)
        report["scales"][str(scale)] = dict(bars=int(len(B["ts"])), unit_bps_median=round(float(np.nanmedian(B["u"][WARMUP:])), 1),
                                            fee_in_units=round(float(FEE_BPS / np.nanmedian(B["u"][WARMUP:])), 3))
        rows = []
        for side in ("long", "short"):
            F, out = one_side(B, side)
            rows.extend(score_card(B, side, F, out))
            if args.save and scale in model_scales:
                names = list(F.keys())
                np.save(os.path.join(args.save, "X_%s_%d_%s.npy" % (args.inst, scale, side)), np.column_stack([F[k] for k in names]))
                np.savez(os.path.join(args.save, "Y_%s_%d_%s.npz" % (args.inst, scale, side)), **out)
                json.dump(names, open(os.path.join(args.save, "names_%s.json" % args.inst), "w"))
            del F, out
            gc.collect()
        if args.save and scale in model_scales:
            np.savez(os.path.join(args.save, "meta_%s_%d.npz" % (args.inst, scale)), ts=B["ts"], u=B["u"], close=B["c"])
        report["by_side"].extend(rows)
        report["score_card"].extend(merge_sides(rows))
        del B
        gc.collect()
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)

    print("scale  unit  fee/unit")
    for k, v in report["scales"].items():
        print("%5sm %5.1f  %.2f" % (k, v["unit_bps_median"], v["fee_in_units"]))
    print("\nsetup, long and short pooled, first bar of the setup; managed trade 'base' after fees (design | test), barrier right vs needed (test)")
    for st in ("any", "with the larger trend", "against the larger trend"):
        print("\n-- larger trend: %s" % st)
        for name in sorted({r["setup"] for r in report["score_card"]}):
            line = "  %-52s" % name[:52]
            for scale in scales:
                d = [r for r in report["score_card"] if r["scale"] == scale and r["setup"] == name and r["larger_trend"] == st]
                a = next((r for r in d if r["period"] == "design"), None)
                b = next((r for r in d if r["period"] == "test"), None)
                line += " | %4dm %s %s %s" % (scale, "%+6.1f" % a["net_bps"]["base"] if a else "   .  ", "%+6.1f" % b["net_bps"]["base"] if b else "   .  ",
                                             "(%2.0f/%2.0f n%5d)" % (100 * b["barrier_right"], 100 * b["barrier_right_needed"], b["n"]) if b else " " * 14)
            print(line)


if __name__ == "__main__":
    main()
