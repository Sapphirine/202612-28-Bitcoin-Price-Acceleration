"""Build the event sets on one machine with the same month chunks as the Spark job.

The Spark job is the production path; this script exists so the analysis can be
reproduced on a laptop from the raw candle files alone.

    python -m analysis.build_local --raw 'data/raw/*.csv.gz' --out results/local --modes stop,trend
"""
import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from btcx.config import DEFAULT, MINUTE_MS, PRESETS, RAW_COLUMNS
from btcx.features import build_events

LOOKBACK_BARS = 3000


def read_raw(pattern):
    files = sorted(glob.glob(pattern))
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)[RAW_COLUMNS]
    return raw.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def month_edges(ts):
    first, last = (pd.Timestamp(int(t), unit="ms").to_period("M") for t in (ts[0], ts[-1]))
    starts = pd.period_range(first, last + 1, freq="M").to_timestamp()
    return starts.as_unit("ms").asi8


def _one(args):
    raw, params, lo, hi = args
    ev, _ = build_events(raw, params)
    return ev[(ev["ts"] >= lo) & (ev["ts"] < hi)]


def build(raw, params, workers=2):
    """Events of the whole history, computed month by month with look-back and look-ahead margins."""
    ts = raw["ts"].to_numpy()
    edges = month_edges(ts)
    step = params.bar_min * MINUTE_MS
    jobs = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        a = np.searchsorted(ts, lo - LOOKBACK_BARS * step)
        b = np.searchsorted(ts, hi + (params.max_hold + 5) * step)
        jobs.append((raw.iloc[a:b], params, lo, hi))
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_one, jobs))
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="stop,trend")
    ap.add_argument("--bar-min", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    raw = read_raw(args.raw)
    print("candles: %d  %s -> %s" % (len(raw), pd.to_datetime(raw.ts.iloc[0], unit="ms"), pd.to_datetime(raw.ts.iloc[-1], unit="ms")), flush=True)
    for mode in args.modes.split(","):
        t0 = time.time()
        params = replace(PRESETS[mode], bar_min=args.bar_min)
        ev = build(raw, params, args.workers)
        ev["mode"] = mode
        name = "events_%s%s.parquet" % (mode, "" if args.bar_min == 1 else "_%dm" % args.bar_min)
        ev.drop(columns=["exit_reason"]).assign(exit_reason=ev["exit_reason"].astype(str)).to_parquet(os.path.join(args.out, name), index=False)
        print("%s: %d events in %.0f s -> %s" % (mode, len(ev), time.time() - t0, name), flush=True)
        print(ev[ev.closed == 1].groupby("etype").agg(n=("gross_ret", "size"), mean_bps=("gross_ret", lambda x: 1e4 * x.mean()),
              win=("gross_ret", lambda x: (x > 0).mean()), pos10=("gross_ret", lambda x: (x > 0.001).mean()),
              bars=("bars_held", "mean")).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
