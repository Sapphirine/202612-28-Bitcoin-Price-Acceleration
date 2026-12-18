"""One-minute bars with taker flow for several instruments, rebuilt from the exchange's tick archive.

Dataproc job (driver only, a pool of worker processes). For every instrument and day the archive file is
downloaded, reduced to 1,440 one-minute bars (open, high, low, close, volume bought and sold by takers, number
of fills) and thrown away. One file per instrument and year goes to the bucket.

The archive cuts its days at 16:00 UTC; bars are placed by their own time stamps, so the yearly files are plain
UTC minutes.

    gcloud dataproc jobs submit pyspark minute_bars_job.py --py-files btcx.zip -- \
        --inst ETH-USDT-SWAP,SOL-USDT-SWAP --start 2022-01-01 --end 2026-12-07 --out gs://BUCKET/minute
"""
import argparse
import datetime as dt
import io
import multiprocessing as mp
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

URL = "https://www.okx.com/cdn/okex/traderecords/trades/daily/{ymd}/{inst}-trades-{day}.zip"
MIN_MS = 60_000


def fetch(inst, day, tries=4):
    req = urllib.request.Request(URL.format(ymd=day.strftime("%Y%m%d"), inst=inst, day=day.isoformat()), headers={"User-Agent": "curl/8.5.0"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except Exception as e:
            if "404" in str(e):
                return None
            time.sleep(3 * (k + 1))
    return None


def one_day(job):
    """Minute bars of one archive file: rows of (minute since epoch, open, high, low, close, buy, sell, fills)."""
    inst, day = job
    blob = fetch(inst, day)
    if blob is None:
        return inst, day, None
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = z.read(z.namelist()[0])
    # two layouts exist: instrument_name, trade_id, side, price, size, created_time[, source], and an older one with
    # a bilingual header that is not UTF-8: trade_id, side, size, price, created_time
    head = raw[:300].split(b"\n", 1)[0]
    if head.startswith(b"trade_id") or head.count(b",") == 4:
        pos, cols = [1, 2, 3, 4], ["side", "size", "price", "created_time"]
    else:
        pos, cols = [2, 3, 4, 5], ["side", "price", "size", "created_time"]
    df = pd.read_csv(io.BytesIO(raw), header=None, skiprows=1, usecols=pos, encoding_errors="replace",
                     dtype={pos[0]: "str", pos[1]: "float64", pos[2]: "float64", pos[3]: "int64"})
    df.columns = cols
    if len(df) == 0:
        return inst, day, None
    df = df.sort_values("created_time", kind="stable")
    m = (df["created_time"].to_numpy() // MIN_MS).astype(np.int64)
    price = df["price"].to_numpy()
    size = df["size"].to_numpy()
    buy = df["side"].str.lower().to_numpy() == "buy"
    head = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
    tail = np.r_[head[1:] - 1, len(m) - 1]
    out = np.empty((len(head), 8))
    out[:, 0] = m[head]
    out[:, 1] = price[head]
    out[:, 2] = np.maximum.reduceat(price, head)
    out[:, 3] = np.minimum.reduceat(price, head)
    out[:, 4] = price[tail]
    out[:, 5] = np.add.reduceat(np.where(buy, size, 0.0), head)
    out[:, 6] = np.add.reduceat(np.where(buy, 0.0, size), head)
    out[:, 7] = tail - head + 1
    return inst, day, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True)
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    d0, d1 = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    days = [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]
    work = "/var/tmp/minute"
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for inst in args.inst.split(","):
            parts, missing, fills = [], 0, 0
            for _, _, bars in pool.imap(one_day, [(inst, d) for d in days], chunksize=4):
                if bars is None:
                    missing += 1
                else:
                    parts.append(bars)
                    fills += int(bars[:, 7].sum())
            if not parts:
                print("%s: nothing in the archive" % inst, flush=True)
                continue
            a = np.concatenate(parts)
            a = a[np.argsort(a[:, 0], kind="stable")]
            # a minute that straddles two archive files appears twice: merge
            df = pd.DataFrame(a, columns=["minute", "open", "high", "low", "close", "buy", "sell", "fills"])
            g = df.groupby("minute", sort=True)
            df = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                       buy=("buy", "sum"), sell=("sell", "sum"), fills=("fills", "sum")).reset_index()
            path = os.path.join(work, "%s_1m.npz" % inst)
            np.savez_compressed(path, minute=df["minute"].to_numpy(dtype=np.int64), open=df["open"].to_numpy(dtype=np.float64),
                                high=df["high"].to_numpy(dtype=np.float64), low=df["low"].to_numpy(dtype=np.float64),
                                close=df["close"].to_numpy(dtype=np.float64), buy=df["buy"].to_numpy(dtype=np.float32),
                                sell=df["sell"].to_numpy(dtype=np.float32), fills=df["fills"].to_numpy(dtype=np.int32))
            subprocess.run(["gcloud", "storage", "cp", "--quiet", path, args.out.rstrip("/") + "/"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("%s: %d minutes, %d fills, %d days missing, %.1f MB, %.0f s" % (inst, len(df), fills, missing, os.path.getsize(path) / 1e6,
                                                                               time.time() - t0), flush=True)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    sys.exit(main())
