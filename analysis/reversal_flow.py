"""Reversal candidates with what the tape looked like at that moment (order flow and second-level features).

Runs where the second-level feature matrices are (``analysis.seconds_features`` on the tick history). The
candidates are those of ``analysis.reversal_model``: every first crossing of 3, 4 and 5 standard deviations by
the 30-minute to 8-hour return. For each one the script takes the second-level feature row at the first second
of the next minute, read for the side that fades the move (the mirrored row for a sale), and writes one small
table: time, move length, level, side, the result of the fade, and about 140 features.

The table is joined to the minute-level features on (time, move length, level) and lets the reversal model see
who was trading when the move ended.

    python -m analysis.reversal_flow --dir sec --out reversal_candidates.parquet
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

MOVES = (30, 60, 120, 240, 480)
LEVELS = (3.0, 4.0, 5.0)
LOOKBACK = 30 * 1_440


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    info = json.load(open(os.path.join(args.dir, "info.json")))
    names = info["features"]
    ts0 = info["ts0"]
    assert ts0 % 60_000 == 0, "the tape must start on a minute"
    meta = pd.read_parquet(os.path.join(args.dir, "meta.parquet"), columns=["idx"])
    idx = meta["idx"].to_numpy()
    po = np.load(os.path.join(args.dir, "po.npy"), mmap_mode="r")
    F0 = np.load(os.path.join(args.dir, "F0.npy"), mmap_mode="r")
    F1 = np.load(os.path.join(args.dir, "F1.npy"), mmap_mode="r")
    n_min = po.shape[0] // 60 - 1
    o = np.asarray(po[0:60 * n_min:60], dtype=np.float64)             # open of every minute, log bps
    c = np.asarray(po[60:60 * (n_min + 1):60], dtype=np.float64)      # open of the next minute stands for the close

    rows = []
    for k in MOVES:
        r = np.zeros(n_min)
        r[k:] = c[k:] - c[:-k]
        sd = pd.Series(r).rolling(LOOKBACK, min_periods=LOOKBACK // 2).std().shift(1).to_numpy()
        z = np.where(np.isfinite(sd) & (sd > 0), r / np.where(sd > 0, sd, 1.0), 0.0)
        a = np.abs(z)
        for level in LEVELS:
            cross = np.flatnonzero((a[1:] >= level) & (a[:-1] < level)) + 1
            last = -10 ** 9
            for t in cross:
                if t - last < k // 4 or t < 43_200 + 10 or t + 1 + k + 2 >= n_min:
                    continue
                last = t
                rows.append((t, k, level, -np.sign(z[t]), z[t]))
    ev = pd.DataFrame(rows, columns=["t", "k", "level", "side", "z"]).sort_values("t").reset_index(drop=True)
    t = ev["t"].to_numpy()
    k = ev["k"].to_numpy()
    side = ev["side"].to_numpy()
    ev["ts_key"] = ts0 + 60_000 * (t + 1)                              # open time of the minute in which the trade is entered
    ev["result"] = side * (c[t + k // 2] - o[t + 1])
    ev["result_full"] = side * (c[t + k] - o[t + 1])
    second = 60 * (t + 1)                                              # first second of the next minute
    pos = np.searchsorted(idx, second)
    ok = (pos < len(idx)) & (idx[np.minimum(pos, len(idx) - 1)] == second)
    ev = ev[ok].reset_index(drop=True)
    pos, side = pos[ok], side[ok]
    order = np.argsort(pos)
    X = np.empty((len(ev), len(names)), dtype=np.float32)
    buy = side[order] > 0
    X[order[buy]] = np.asarray(F0[pos[order][buy]])[:, :len(names)]
    X[order[~buy]] = np.asarray(F1[pos[order][~buy]])[:, :len(names)]
    feats = pd.DataFrame(X, columns=["s_" + f for f in names])
    out = pd.concat([ev[["ts_key", "k", "level", "side", "z", "result", "result_full"]], feats], axis=1)
    out.to_parquet(args.out)
    print("%d candidates with second-level features (%d without a row); %s to %s" % (
        len(out), int((~ok).sum()), pd.to_datetime(out["ts_key"].min(), unit="ms"), pd.to_datetime(out["ts_key"].max(), unit="ms")), flush=True)
    for level in LEVELS:
        for kk in MOVES:
            m = (out["level"] == level) & (out["k"] == kk)
            if m.sum() >= 20:
                r = out.loc[m, "result"]
                print("   %4dm %g sd: n %5d  right %.1f%%  %+6.1f bps before fees" % (kk, level, m.sum(), 100 * (r > 0).mean(), r.mean()), flush=True)


if __name__ == "__main__":
    main()
