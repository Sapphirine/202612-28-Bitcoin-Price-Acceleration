"""Tick-by-tick trades from the exchange's public archive, reduced to what the second-level study needs.

OKX publishes every fill of a day as one zip file (about 13 million rows a day for BTC-USDT-SWAP in late
2026). Keeping the fills is not practical, so each day is reduced to two small tables:

flow, one row per second
    volume bought and sold by takers, the number of taker orders on each side, the largest taker order,
    the volume that came in orders of at least BIG contracts, and the widest price range one order swept.
    Fills with the same millisecond and side are counted as one taker order.

px100, one value per 100 milliseconds
    the last traded price (x10, an integer), carried forward through empty intervals.

The archive cuts its days at midnight Hong Kong time, so the file of a day starts at 16:00 UTC of the day
before. The tables keep that cut: row 0 of the file named D is D-1 16:00:00 UTC.

    python collector/okx_ticks.py --inst BTC-USDT-SWAP --days 120 --out data/ticks [--shard 0/2]
"""
import argparse
import datetime as dt
import io
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

URL = "https://www.okx.com/cdn/okex/traderecords/trades/daily/{ymd}/{inst}-trades-{day}.zip"
BIG = 1_000.0            # contracts; 10 BTC for BTC-USDT-SWAP
DAY_MS = 86_400_000
ARCHIVE_UTC_OFFSET_MS = 8 * 3_600_000     # the archive's day starts this long before UTC midnight


def reduce_day(df, day0):
    """df: side, price, size, created_time of the 24 hours that start at day0 (ms, any order). Returns the arrays
    of both tables and the number of fills that fell outside those 24 hours."""
    df = df.sort_values("created_time", kind="stable")
    t = df["created_time"].to_numpy(dtype=np.int64) - day0
    keep = (t >= 0) & (t < DAY_MS)
    outside = int((~keep).sum())
    t = t[keep]
    price = df["price"].to_numpy(dtype=np.float64)[keep]
    size = df["size"].to_numpy(dtype=np.float64)[keep]
    buy = (df["side"].to_numpy() == "buy")[keep]
    n = t.size
    sec = t // 1000

    out = {}
    out["buy_vol"] = np.bincount(sec[buy], weights=size[buy], minlength=86_400).astype(np.float32)
    out["sell_vol"] = np.bincount(sec[~buy], weights=size[~buy], minlength=86_400).astype(np.float32)
    out["buy_fills"] = np.minimum(np.bincount(sec[buy], minlength=86_400), 65_535).astype(np.uint16)
    out["sell_fills"] = np.minimum(np.bincount(sec[~buy], minlength=86_400), 65_535).astype(np.uint16)

    # 1-second candles from the fills (prices x10); a second without a trade repeats the last price
    head = np.flatnonzero(np.r_[True, sec[1:] != sec[:-1]])
    s_has = sec[head]
    close = np.full(86_400, np.nan)
    close[s_has] = price[np.r_[head[1:] - 1, n - 1]]
    close = pd.Series(close).ffill().bfill().to_numpy()
    candle = {"open": close.copy(), "high": close.copy(), "low": close.copy(), "close": close}
    candle["open"][s_has] = price[head]
    candle["high"][s_has] = np.maximum.reduceat(price, head)
    candle["low"][s_has] = np.minimum.reduceat(price, head)
    for k, v in candle.items():
        out[k] = np.round(v * 10.0).astype(np.int32)

    new = np.ones(n, dtype=bool)                       # a new taker order: the millisecond or the side changes
    new[1:] = (t[1:] != t[:-1]) | (buy[1:] != buy[:-1])
    first = np.flatnonzero(new)
    o_size = np.add.reduceat(size, first)
    o_sec = sec[first]
    o_buy = buy[first]
    o_sweep = 1e4 * (np.maximum.reduceat(price, first) / np.minimum.reduceat(price, first) - 1.0)
    for name, m in (("buy", o_buy), ("sell", ~o_buy)):
        out[name + "_orders"] = np.minimum(np.bincount(o_sec[m], minlength=86_400), 65_535).astype(np.uint16)
        big = m & (o_size >= BIG)
        out[name + "_big"] = np.bincount(o_sec[big], weights=o_size[big], minlength=86_400).astype(np.float32)
        mx = np.zeros(86_400)
        np.maximum.at(mx, o_sec[m], o_size[m])
        out[name + "_max"] = mx.astype(np.float32)
        sw = np.zeros(86_400)
        np.maximum.at(sw, o_sec[m], o_sweep[m])
        out[name + "_sweep"] = sw.astype(np.float32)

    b = t // 100
    last = np.flatnonzero(np.r_[b[1:] != b[:-1], True])
    px = np.full(864_000, np.nan)
    px[b[last]] = price[last]
    px = pd.Series(px).ffill().bfill().to_numpy()
    out["px100"] = np.round(px * 10.0).astype(np.int32)
    out["trades"] = np.int64(n)
    out["start_ms"] = np.int64(day0)
    return out, outside


def fetch(inst, day, tries=4):
    url = URL.format(ymd=day.strftime("%Y%m%d"), inst=inst, day=day.isoformat())
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})      # the archive refuses the default agent
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except Exception as e:                           # the archive of a day appears some hours after it ends
            if "404" in str(e):
                return None
            print("%s: %r, retrying" % (day, e), flush=True)
            time.sleep(3 * (k + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default="BTC-USDT-SWAP")
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--end", default="", help="last day (UTC, YYYY-MM-DD); default yesterday")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th day starting at i, to run several copies")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    i, n = (int(x) for x in args.shard.split("/"))
    end = dt.date.fromisoformat(args.end) if args.end else dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    t0 = time.time()
    for k in range(args.days):
        if k % n != i:
            continue
        day = end - dt.timedelta(days=k)
        path = os.path.join(args.out, "%s_ticks_%s.npz" % (args.inst, day.isoformat()))
        if os.path.exists(path):
            continue
        blob = fetch(args.inst, day)
        if blob is None:
            print("%s not available" % day, flush=True)
            continue
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            with z.open(z.namelist()[0]) as f:
                df = pd.read_csv(f, usecols=["side", "price", "size", "created_time"],
                                 dtype={"side": "category", "price": "float64", "size": "float64", "created_time": "int64"})
        del blob
        day0 = int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() * 1000) - ARCHIVE_UTC_OFFSET_MS
        out, outside = reduce_day(df, day0)
        del df
        np.savez_compressed(path + ".tmp.npz", **out)
        os.replace(path + ".tmp.npz", path)
        print("%s trades=%d outside=%d file=%.1fMB elapsed=%.0fs" % (day, int(out["trades"]), outside, os.path.getsize(path) / 1e6,
                                                                       time.time() - t0), flush=True)
    print("SHARD DONE %s elapsed=%.0fs" % (args.shard, time.time() - t0), flush=True)


if __name__ == "__main__":
    sys.exit(main())
