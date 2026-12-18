"""Short-term reversal with other signals: which extreme moves come back, and which keep going?

``analysis.reversal`` shows that fading an extreme move pays after fees at horizons of hours. This script keeps
that as the primary signal and asks whether other information improves it (meta-labelling):

candidates  every first crossing of 3, 4 and 5 standard deviations by the 30-minute to 8-hour return (standard
            deviation of the previous 30 days). The trade fades the move at the next open and holds half the
            length of the move.
features    how extreme the move is on every horizon, its shape (a steady grind or a climax at the end, how
            straight, how much of it came in the last bars, rejection wicks), volume (against the month, and
            the last minutes against the move), the volatility regime, the trend of the last week and month
            relative to the trade, and the time of day and week.
model       gradient-boosted trees that predict the result of the trade in bps, trained on all earlier years
            and scored on the next one (2023 to 2026 are each scored by a model that never saw them).
test        the candidates of each scored year are traded one position at a time: all of them, and only those
            the model ranks in the upper half or third of that year's scores.

    python -m analysis.reversal_model --raw 'data/raw/*.csv.gz' --out results/reversal_model.json
"""
import argparse
import json
import math

import lightgbm as lgb
import numpy as np
import pandas as pd

from analysis.build_local import read_raw
from btcx.indicators import regularize

FEE_BPS = 10.0
MOVES = (30, 60, 120, 240, 480)
LEVELS = (3.0, 4.0, 5.0)
CONTEXT = (5, 15, 30, 60, 120, 240, 480, 1_440, 10_080, 43_200)
LOOKBACK = 30 * 1_440
YEARS = (2023, 2024, 2025, 2026)
PARAMS = dict(objective="huber", alpha=150.0, learning_rate=0.03, num_leaves=8, min_data_in_leaf=150, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, num_threads=2, verbose=-1, seed=3)


def stats(r, days):
    n = len(r)
    if n < 8:
        return dict(n=int(n))
    net = r - FEE_BPS
    se = r.std(ddof=1) / math.sqrt(n)
    eq = np.concatenate([[0.0], np.cumsum(net)])
    return dict(n=int(n), per_year=round(n / (days / 365.25), 1), right=round(float((r > 0).mean()), 4),
                gross_bps=round(float(r.mean()), 2), net_bps=round(float(net.mean()), 2), t_net=round(float(net.mean() / se), 2),
                worst_bps=round(float(r.min()), 0), max_drawdown_bps=round(float((np.maximum.accumulate(eq) - eq).max()), 0),
                total_net_bps=round(float(net.sum()), 0))


def one_at_a_time(t, hold):
    keep, free = [], -1
    for i in np.argsort(t, kind="stable"):
        if t[i] >= free:
            keep.append(i)
            free = t[i] + 1 + hold[i]
    return np.asarray(keep, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--moves", default=",".join(str(x) for x in MOVES), help="lengths of the move in minutes")
    ap.add_argument("--levels", default=",".join("%g" % x for x in LEVELS), help="standard deviations that make a candidate")
    args = ap.parse_args()
    moves = tuple(int(x) for x in args.moves.split(","))
    levels = tuple(float(x) for x in args.levels.split(","))
    base = regularize(read_raw(args.raw))
    ts = base["ts"].to_numpy()
    o, h, l, c = (1e4 * np.log(base[k].to_numpy()) for k in ("open", "high", "low", "close"))
    v = base["vol_quote"].to_numpy() if "vol_quote" in base else base["vol"].to_numpy()
    n = len(c)
    cv = np.cumsum(v)
    ca = np.cumsum(np.abs(np.diff(c, prepend=c[0])))

    ret, sd = {}, {}
    for k in sorted(set(CONTEXT) | set(moves)):
        r = np.zeros(n)
        r[k:] = c[k:] - c[:-k]
        ret[k] = r
        if k <= 1_440:
            sd[k] = pd.Series(r).rolling(LOOKBACK, min_periods=LOOKBACK // 2).std().shift(1).to_numpy()
    sd1 = sd[1_440] / math.sqrt(1_440.0)                       # per-minute scale of the last month
    r1 = np.diff(c, prepend=c[0])
    day_sd = pd.Series(r1).rolling(1_440, min_periods=720).std().to_numpy()
    month_sd = pd.Series(r1).rolling(LOOKBACK, min_periods=LOOKBACK // 2).std().to_numpy()

    rows = []
    for k in moves:
        z = np.where(sd[k] > 0, ret[k] / np.where(sd[k] > 0, sd[k], 1.0), 0.0)
        z[~np.isfinite(sd[k])] = 0.0
        a = np.abs(z)
        for level in levels:
            cross = np.flatnonzero((a[1:] >= level) & (a[:-1] < level)) + 1
            last = -10 ** 9
            for t in cross:
                if t - last < k // 4 or t < 43_200 + 10 or t + 1 + k + 2 >= n:
                    continue
                last = t
                rows.append((t, k, level, -np.sign(z[t])))
    ev = pd.DataFrame(rows, columns=["t", "k", "level", "side"]).sort_values("t").reset_index(drop=True)
    t = ev["t"].to_numpy()
    k = ev["k"].to_numpy()
    side = ev["side"].to_numpy()
    hold = k // 2
    ev["result"] = side * (c[t + hold] - o[t + 1])
    ev["result_full"] = side * (c[t + k] - o[t + 1])
    ev["ts"] = ts[t]
    ev["year"] = pd.to_datetime(ev["ts"], unit="ms").dt.year
    ev["hold"] = hold

    f = {}
    for w in CONTEXT:                                          # the move on every horizon, read against the trade
        scale = sd[w] if w in sd else sd1 * math.sqrt(w)
        f["z_%d" % w] = -side * ret[w][t] / scale[t]
    move = -side * (c[t] - c[t - k])                           # size of the move being faded (positive)
    f["move_units"] = move / (sd1[t] * np.sqrt(k))
    f["move_bps"] = move
    for share in (0.1, 0.25, 0.5):                             # how much of it came at the end
        w = np.maximum((k * share).astype(int), 1)
        f["late_%d" % round(100 * share)] = -side * (c[t] - c[t - w]) / np.where(move > 0, move, 1.0)
    f["straight"] = move / np.maximum(ca[t] - ca[t - k], 1e-9)
    f["last_bar"] = -side * (c[t] - o[t]) / (sd1[t] + 1e-9)
    for w in (1, 3, 5):                                        # rejection: close back inside the range of the last bars
        hi = pd.Series(h).rolling(w).max().to_numpy()[t]
        lo = pd.Series(l).rolling(w).min().to_numpy()[t]
        rng = np.maximum(hi - lo, 1e-9)
        f["reject_%d" % w] = np.where(side > 0, (c[t] - lo) / rng, (hi - c[t]) / rng)
    month_v = (cv[t] - cv[t - LOOKBACK]) / LOOKBACK + 1e-9
    f["volume_move"] = np.log(((cv[t] - cv[t - k]) / k + 1e-9) / month_v)
    f["volume_last5"] = np.log(((cv[t] - cv[t - 5]) / 5 + 1e-9) / ((cv[t] - cv[t - k]) / k + 1e-9))
    f["volume_last1"] = np.log((v[t] + 1e-9) / ((cv[t] - cv[t - k]) / k + 1e-9))
    f["vol_regime"] = np.log(day_sd[t] / month_sd[t])
    f["vol_level"] = np.log(month_sd[t])
    for w in (60, 240, 1_440, 10_080):                         # where price sits in its recent range, read for the trade
        hi = pd.Series(h).rolling(w).max().to_numpy()[t]
        lo = pd.Series(l).rolling(w).min().to_numpy()[t]
        pos = (c[t] - lo) / np.maximum(hi - lo, 1e-9)
        f["room_%d" % w] = np.where(side > 0, 1.0 - pos, pos)
    hour = (ts[t] // 1000 % 86_400) / 86_400.0
    f["hour_sin"], f["hour_cos"] = np.sin(2 * math.pi * hour), np.cos(2 * math.pi * hour)
    f["weekend"] = (pd.to_datetime(ts[t], unit="ms").dayofweek >= 5).astype(float)
    f["k"], f["level"], f["buy"] = k.astype(float), ev["level"].to_numpy(), (side > 0).astype(float)
    X = pd.DataFrame(f)
    names = list(X.columns)

    days_all = (ts[-1] - ts[0]) / 86.4e6
    report = {"fee_bps": FEE_BPS, "moves": list(moves), "levels": list(levels), "candidates": int(len(ev)), "features": names, "years": {},
              "all_candidates_by_level": {}}
    for level in levels:
        for kk in moves:
            m = ((ev["level"] == level) & (ev["k"] == kk)).to_numpy()
            report["all_candidates_by_level"]["%dm_%gsd" % (kk, level)] = stats(ev["result"].to_numpy()[m], days_all)

    pooled = {"all": [], "upper half": [], "upper third": [], "upper half, 4 sd and more": [], "5 sd, all": [], "5 sd, upper half": []}
    importance = np.zeros(len(names))
    y = np.clip(ev["result"].to_numpy(), -400.0, 400.0)
    for year in YEARS:
        start = pd.Timestamp("%d-01-01" % year).value // 10 ** 6
        tr = (ev["ts"].to_numpy() < start - 86_400_000).nonzero()[0]
        te = (ev["year"].to_numpy() == year).nonzero()[0]
        if len(tr) < 500 or len(te) < 50:
            continue
        model = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], y[tr]), 250)
        importance += model.feature_importance("gain")
        pred = model.predict(X.iloc[te])
        res = ev["result"].to_numpy()[te]
        tt, hh, lv = t[te], hold[te], ev["level"].to_numpy()[te]
        days = 365.25 if year < YEARS[-1] else (ts[-1] - start) / 86.4e6
        picks = {"all": np.ones(len(te), bool), "upper half": pred >= np.quantile(pred, 0.5), "upper third": pred >= np.quantile(pred, 2 / 3),
                 "upper half, 4 sd and more": (pred >= np.quantile(pred, 0.5)) & (lv >= 4), "5 sd, all": lv >= 5,
                 "5 sd, upper half": (lv >= 5) & (pred >= (np.quantile(pred[lv >= 5], 0.5) if (lv >= 5).any() else np.inf))}
        report["years"][year] = {"candidates": int(len(te)), "rank_correlation": round(float(pd.Series(pred).corr(pd.Series(res), method="spearman")), 4)}
        for name, m in picks.items():
            i = np.flatnonzero(m)
            i = i[one_at_a_time(tt[i], hh[i])]
            report["years"][year][name] = stats(res[i], days)
            pooled[name].append(res[i])
    test_days = (ts[-1] - pd.Timestamp("%d-01-01" % YEARS[0]).value // 10 ** 6) / 86.4e6
    report["pooled"] = {name: stats(np.concatenate(v_), test_days) for name, v_ in pooled.items() if v_}
    imp = pd.Series(importance, index=names).sort_values(ascending=False)
    report["top_features"] = [(a, round(float(b / imp.sum()), 4)) for a, b in imp.head(12).items()]
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)

    print("%d candidates in %.1f years" % (len(ev), days_all / 365.25))
    print("fade and hold half the move, every candidate of one kind (7 years, overlapping):")
    for name, s in report["all_candidates_by_level"].items():
        if s.get("n", 0) >= 8:
            print("   %-10s n %5d  right %.1f%%  %+6.1f before, %+6.1f after fees (t %+.1f)" % (name, s["n"], 100 * s["right"], s["gross_bps"], s["net_bps"], s["t_net"]))
    print("\nscored years, one position at a time:")
    for year, yr in report["years"].items():
        print("  %d (%d candidates, rank correlation of score and result %+.3f)" % (year, yr["candidates"], yr["rank_correlation"]))
        for name in pooled:
            s = yr[name]
            if s.get("n", 0) >= 8:
                print("      %-26s n %4d  right %.1f%%  %+6.1f after fees (t %+.1f)  worst %+.0f  drawdown %.0f" % (
                    name, s["n"], 100 * s["right"], s["net_bps"], s["t_net"], s["worst_bps"], s["max_drawdown_bps"]))
    print("\n2023-2026 together:")
    for name, s in report["pooled"].items():
        print("      %-26s n %4d (%.0f a year)  right %.1f%%  %+6.1f before, %+6.1f after fees (t %+.1f)  worst %+.0f  drawdown %.0f  total %+.0f" % (
            name, s["n"], s["per_year"], 100 * s["right"], s["gross_bps"], s["net_bps"], s["t_net"], s["worst_bps"], s["max_drawdown_bps"], s["total_net_bps"]))
    print("most used features:", [a for a, _ in report["top_features"]])


if __name__ == "__main__":
    main()
