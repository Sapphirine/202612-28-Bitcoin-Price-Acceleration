"""Outcome-first models: which moments are followed by a real move?

The rule-based tests fix an exit and ask whether the trade paid. Here the question is put the way a
discretionary trader puts it: from this moment, does price run X in my direction before it goes Y against
me? The label depends on direction only (in a market without direction the answer is yes with probability
Y / (X + Y), whatever the volatility), so a model that scores well on it has found direction, not size.

For every decision point of the 1-minute trend set and several (X, Y) pairs the script

* computes the outcome on the 1-minute path (target, stop, or the return after four hours),
* trains gradient-boosted trees on 2020-2024 with the validation year for early stopping,
* keeps the highest-scored signals, a handful per day, with the cut-off taken from the validation year, and
* trades them one at a time through 2026 with the taker fee.

A pair (X, Y) pays when the share of winners exceeds (Y + fee) / (X + Y). The report puts the share the
model reaches next to that number.

    python -m analysis.barriers --raw 'data/raw/*.csv.gz' --events results/local --out results/barriers.json
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis.build_local import read_raw
from analysis.lab import FEATURES, TEST_START, VAL_START, load
from btcx.config import MINUTE_MS
from btcx.indicators import regularize

FEE_BPS = 10.0
HORIZON = 240                       # bars
PAIRS = [(30, 10), (50, 10), (50, 20), (100, 20), (100, 30), (200, 40)]
PER_DAY = (3, 10, 30)


def outcomes(ev, base, pairs=PAIRS, horizon=HORIZON, chunk=20_000):
    """First barrier touched after the entry (next open) for every event; returns bps per (X, Y) pair and the exit bar."""
    o, h, l, c = (base[k].to_numpy() for k in ("open", "high", "low", "close"))
    g = ((ev["ts"].to_numpy() - int(base["ts"].iloc[0])) // MINUTE_MS).astype(np.int64)
    ok = g + horizon + 2 < len(o)
    d = ev["dir"].to_numpy().astype(np.float32)
    n = len(ev)
    res = {p: np.full(n, np.nan, dtype=np.float32) for p in pairs}
    bars = {p: np.full(n, horizon, dtype=np.int32) for p in pairs}
    xs, ys = sorted({p[0] for p in pairs}), sorted({p[1] for p in pairs})
    idx_ok = np.flatnonzero(ok)
    for a in range(0, len(idx_ok), chunk):
        sel = idx_ok[a:a + chunk]
        win = g[sel][:, None] + 1 + np.arange(horizon)[None, :]
        entry = o[g[sel] + 1][:, None]
        up = (h[win] / entry - 1.0) * 1e4
        dn = (1.0 - l[win] / entry) * 1e4
        long = (d[sel] > 0)[:, None]
        fav, adv = np.where(long, up, dn), np.where(long, dn, up)          # distance for and against the trade
        first_fav = {x: np.where((fav >= x).any(axis=1), (fav >= x).argmax(axis=1), horizon + 1) for x in xs}
        first_adv = {y: np.where((adv >= y).any(axis=1), (adv >= y).argmax(axis=1), horizon + 1) for y in ys}
        last = d[sel] * (c[g[sel] + horizon] / entry[:, 0] - 1.0) * 1e4
        for x, y in pairs:
            tf, ta = first_fav[x], first_adv[y]
            out = np.where(ta <= np.minimum(tf, horizon), -y, np.where(tf <= horizon, x, last))   # same bar: the stop first
            res[(x, y)][sel] = out
            bars[(x, y)][sel] = np.minimum(np.minimum(tf, ta), horizon - 1) + 1
    return res, bars


def fit(ev, y, features, seed=11):
    tr, va = (ev["split"] == "train").to_numpy() & np.isfinite(y), (ev["split"] == "val").to_numpy() & np.isfinite(y)
    params = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=63, min_data_in_leaf=800, feature_fraction=0.6,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=30.0, num_threads=2, verbose=-1, seed=seed)
    dtr = lgb.Dataset(ev.loc[tr, features], y[tr])
    dva = lgb.Dataset(ev.loc[va, features], y[va], reference=dtr)
    model = lgb.train(params, dtr, 1500, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    return model, model.predict(ev[features], num_iteration=model.best_iteration)


def trade(ts, bars_held, result, score, cut):
    """Take signals at or above the cut-off, one position at a time; returns the indices taken."""
    order = np.argsort(ts, kind="stable")
    taken, free = [], -1
    for i in order:
        if score[i] >= cut and ts[i] >= free:
            taken.append(i)
            free = ts[i] + (int(bars_held[i]) + 1) * MINUTE_MS
    return np.asarray(taken, dtype=np.int64)


def evaluate(ev, res, bars, score, pair, split, cut):
    k = np.flatnonzero((ev["split"] == split).to_numpy() & np.isfinite(res[pair]))
    ts = ev["ts"].to_numpy()[k]
    taken = k[trade(ts, bars[pair][k], res[pair][k], score[k], cut)]
    if len(taken) < 20:
        return dict(trades=int(len(taken)))
    x, y = pair
    r = res[pair][taken]
    days = (ts.max() - ts.min()) / 86.4e6
    net = r - FEE_BPS
    eq = np.cumsum(net)
    dd = float((np.maximum.accumulate(np.concatenate([[0.0], eq])) - np.concatenate([[0.0], eq])).max())
    return dict(trades=int(len(taken)), per_day=round(len(taken) / days, 2), hit_target=round(float((r >= x).mean()), 4),
                hit_stop=round(float((r <= -y).mean()), 4), win_net=round(float((net > 0).mean()), 4),
                gross_bps=round(float(r.mean()), 2), net_bps=round(float(net.mean()), 2),
                t_net=round(float(net.mean() / (net.std(ddof=1) / np.sqrt(len(net)))), 2),
                total_net_bps=round(float(net.sum()), 0), max_drawdown_bps=round(dd, 0),
                minutes_held=round(float(bars[pair][taken].mean()), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = regularize(read_raw(args.raw))
    ev = load(args.events + "/events_trend.parquet")
    ev = ev[FEATURES + ["ts", "dir", "etype", "split"]].reset_index(drop=True)
    res, bars = outcomes(ev, base)
    del base
    val_days = (TEST_START - VAL_START) / 86.4e6
    out = {"fee_bps": FEE_BPS, "horizon_bars": HORIZON, "pairs": []}
    for pair in PAIRS:
        x, y = pair
        r = res[pair]
        label = (r >= x).astype(np.float32)
        label[~np.isfinite(r)] = np.nan
        model, score = fit(ev, label, FEATURES)
        need = (y + FEE_BPS) / (x + y)
        row = dict(target_bps=x, stop_bps=y, win_share_needed=round(need, 4), trees=int(model.best_iteration))
        for split in ("train", "val", "test"):
            k = (ev["split"] == split).to_numpy() & np.isfinite(r)
            row["base_rate_" + split] = round(float(label[k].mean()), 4)
            row["auc_" + split] = round(float(roc_auc_score(label[k], score[k])), 4)
            row["every_signal_gross_bps_" + split] = round(float(r[k].mean()), 2)
        v = np.flatnonzero((ev["split"] == "val").to_numpy() & np.isfinite(r))
        row["policies"] = []
        for per_day in PER_DAY:
            # the cut-off that lets about per_day trades through on the validation year, one position at a time
            lo, hi = 0.0, 1.0
            for _ in range(22):
                mid = (lo + hi) / 2
                n_taken = len(trade(ev["ts"].to_numpy()[v], bars[pair][v], r[v], score[v], mid))
                lo, hi = (mid, hi) if n_taken / val_days > per_day else (lo, mid)
            cut = hi
            row["policies"].append(dict(target_per_day=per_day, cut=round(cut, 4),
                                        val=evaluate(ev, res, bars, score, pair, "val", cut),
                                        test=evaluate(ev, res, bars, score, pair, "test", cut)))
        imp = pd.Series(model.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
        row["top_features"] = [(k, round(float(v / imp.sum()), 4)) for k, v in imp.head(10).items()]
        out["pairs"].append(row)
        print("target +%d / stop -%d bps: needs %.0f%% winners | base %.1f%% | AUC val %.3f test %.3f" % (
            x, y, 100 * need, 100 * row["base_rate_test"], row["auc_val"], row["auc_test"]), flush=True)
        for p in row["policies"]:
            t = p["test"]
            if t.get("trades", 0) >= 20:
                print("    about %2d a day: %5d trades in 2026, winners %.1f%% (stopped %.1f%%), %+.2f bps before and %+.2f after fees (t %+.1f)" % (
                    p["target_per_day"], t["trades"], 100 * t["hit_target"], 100 * t["hit_stop"], t["gross_bps"], t["net_bps"], t["t_net"]), flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
