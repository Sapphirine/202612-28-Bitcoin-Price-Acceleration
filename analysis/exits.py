"""Same entries, different exits: what the exit rule can and cannot change.

Every exit rule is applied to the same entries (the rule's fast breaks and pullback thrusts). The table shows
that the exit decides the *shape* of the results (win rate against payoff) while the mean per trade, which is
what pays the fee, stays where the entries put it.

    python -m analysis.exits --raw 'data/raw/*.csv.gz' --events results/local --out results/exits.json
"""
import argparse
import json

import numpy as np
import pandas as pd

from analysis.build_local import read_raw
from analysis.lab import load
from btcx.config import MINUTE_MS
from btcx.indicators import regularize

H = 120          # bars simulated after the entry


def paths(ev, base):
    """Matrices (events x H) of open/high/low/close after the fill, and moving averages for the cross exits."""
    g = ((ev["ts"].to_numpy() - int(base["ts"].iloc[0])) // MINUTE_MS).astype(np.int64)   # last finished bar
    ok = g + H + 2 < len(base)
    ev, g = ev[ok].reset_index(drop=True), g[ok]
    idx = g[:, None] + 1 + np.arange(H + 1)[None, :]            # bar g+1 is the fill bar
    arr = {k: base[k].to_numpy()[idx] for k in ("open", "high", "low", "close", "ma5", "ma10", "ma20")}
    return ev, arr


def simulate(ev, base, fee_rt, chunk=30_000):
    """Apply every exit rule to the entries, a chunk of events at a time to bound memory."""
    parts = []
    kept = 0
    for lo in range(0, len(ev), chunk):
        sub, arr = paths(ev.iloc[lo:lo + chunk].reset_index(drop=True), base)
        if len(sub):
            parts.append(_returns(sub, arr))
            kept += len(sub)
    rows = []
    for name in parts[0]:
        ret = np.concatenate([p[name][0] for p in parts])
        bars = np.concatenate([p[name][1] for p in parts])
        net = ret - fee_rt
        win, loss = ret[ret > 0], ret[ret <= 0]
        rows.append(dict(exit=name, trades=int(kept), win_gross=float((ret > 0).mean()), win_net=float((net > 0).mean()),
                         avg_win_bps=1e4 * win.mean(), avg_loss_bps=1e4 * loss.mean(),
                         payoff=float(-win.mean() / loss.mean()), gross_bps=1e4 * ret.mean(), net_bps=1e4 * net.mean(),
                         bars=float(bars.mean())))
    return pd.DataFrame(rows)


def _returns(ev, arr):
    s = ev["dir"].to_numpy().astype(float)[:, None]
    a = ev["atr_at_signal"].to_numpy()[:, None]
    level = ev["level"].to_numpy()
    entry = np.where(np.isfinite(level), level, arr["open"][:, 0])[:, None]
    o, h, l, c = (arr[k] for k in ("open", "high", "low", "close"))
    n = len(ev)
    out = {}

    def add(name, ret, bars):
        out[name] = (ret, np.asarray(bars, dtype=float))

    def at_next_open(sig):
        """Exit at the open after the first bar where ``sig`` is true (bar H if never)."""
        k = np.where(sig.any(axis=1), sig.argmax(axis=1), H - 1)
        k = np.minimum(k, H - 1)
        px = o[np.arange(n), k + 1]
        return (s[:, 0] * (px / entry[:, 0] - 1.0)), k + 1

    for w in (20, 10, 5):                                             # close back through a moving average
        add("close crosses MA%d" % w, *at_next_open(s * (c - arr["ma%d" % w]) < 0))
    for k in (3, 5, 10, 30):                                          # fixed holding time
        sig = np.zeros((n, H + 1), dtype=bool); sig[:, k - 1] = True
        add("after %d bars" % k, *at_next_open(sig))
    best = np.maximum.accumulate(s * c, axis=1)
    for k in (1.0, 2.0, 3.0):                                         # trailing stop on closes
        add("trailing stop %.0f ATR" % k, *at_next_open(best - s * c >= k * a))
    fav = np.where(s > 0, h, l)                                       # best and worst price of each bar for the trade
    adv = np.where(s > 0, l, h)
    stop_fill = np.isfinite(level)[:, None] & (np.arange(H + 1)[None, :] == 0)
    adv = np.where(stop_fill, np.where(s > 0, np.minimum(c, entry), np.maximum(c, entry)), adv)   # as in add_outcomes
    for tp, sl in ((0.5, 2.0), (1.0, 2.0), (1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0)):   # take-profit / stop-loss in ATR
        hit_tp = s * (fav - entry) >= tp * a
        hit_sl = s * (entry - adv) >= sl * a
        first_tp = np.where(hit_tp.any(axis=1), hit_tp.argmax(axis=1), H + 5)
        first_sl = np.where(hit_sl.any(axis=1), hit_sl.argmax(axis=1), H + 5)
        horizon = 60
        ret = np.where(first_sl <= np.minimum(first_tp, horizon), -sl * a[:, 0] / entry[:, 0],     # same bar: stop first
                       np.where(first_tp <= horizon, tp * a[:, 0] / entry[:, 0],
                                s[:, 0] * (c[:, horizon] / entry[:, 0] - 1.0)))
        add("take profit %.1f ATR / stop %.0f ATR" % (tp, sl), ret, np.minimum(np.minimum(first_tp, first_sl), horizon) + 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fee-bps", type=float, default=10.0)
    args = ap.parse_args()
    base = regularize(read_raw(args.raw))
    for w in (5, 10, 20):
        base["ma%d" % w] = base["close"].rolling(w).mean()
    out = {}
    stop = load(args.events + "/events_stop.parquet", features=False)
    trend = load(args.events + "/events_trend.parquet", features=False)
    trend = trend[trend.etype.isin(["A", "B"])]
    for name, ev in (("stop_A", stop[stop.etype == "A"]), ("stop_AB", stop), ("close_AB", trend[trend.etype.isin(["A", "B"])])):
        table = simulate(ev.reset_index(drop=True), base, args.fee_bps / 1e4)
        out[name] = table.to_dict("records")
        print("\n== %s: %d entries" % (name, table["trades"].iloc[0]), flush=True)
        print(table.round(3).to_string(index=False))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
