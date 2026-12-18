#!/usr/bin/env python3
"""Download OKX 1-minute candles into monthly gzip CSV files.

Uses the public REST endpoint /api/v5/market/history-candles (100 candles per
request, 20 requests / 2 s per IP). Only the standard library is needed, so the
script runs unchanged in Cloud Shell, on a Compute Engine VM or on a laptop.

    python3 okx_history.py --inst BTC-USDT-SWAP --start 2020-01 --out data/raw

Finished months are skipped on restart, so the job can be resumed at any time.
"""
import argparse
import csv
import gzip
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

BASE = "https://www.okx.com/api/v5/market/history-candles"
MIN_MS = 60_000
PAGE = 100
COLUMNS = ["ts", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote"]


class RateLimiter:
    """Spaces calls evenly so that all threads together stay under the given number of requests per second."""

    def __init__(self, rate):
        self.interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next_t = time.monotonic()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(self.next_t, now)
            self.next_t = t + self.interval
        if t > now:
            time.sleep(t - now)


def fetch_page(inst, after_ms, limiter, retries=10):
    """Return up to 100 candles with ts < after_ms (newest first)."""
    url = "%s?instId=%s&bar=1m&limit=%d&after=%d" % (BASE, inst, PAGE, after_ms)
    last = None
    for attempt in range(retries):
        limiter.wait()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "e6893-btc-project/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read())
            if body.get("code") == "0":
                return body["data"]
            last = "api code %s %s" % (body.get("code"), body.get("msg"))
        except urllib.error.HTTPError as exc:
            last = "http %s" % exc.code
        except Exception as exc:  # timeouts, connection resets
            last = repr(exc)
        time.sleep(min(30.0, 0.5 * (2 ** attempt)))
    raise RuntimeError("giving up on %s (%s)" % (url, last))


def month_bounds(year, month):
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    end = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=timezone.utc)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def download_month(inst, year, month, out_dir, limiter, pool, now_ms):
    start_ms, end_ms = month_bounds(year, month)
    partial = end_ms > now_ms          # the month still in progress is always refreshed
    end_ms = min(end_ms, now_ms)
    path = os.path.join(out_dir, "%s_1m_%04d-%02d.csv.gz" % (inst, year, month))
    if os.path.exists(path) and not partial:
        return None
    anchors = list(range(start_ms + PAGE * MIN_MS, end_ms + PAGE * MIN_MS, PAGE * MIN_MS))
    rows = {}
    for page in pool.map(lambda a: fetch_page(inst, a, limiter), anchors):
        for c in page:
            ts = int(c[0])
            if start_ms <= ts < end_ms and c[8] == "1":
                rows[ts] = c[:8]
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for ts in sorted(rows):
            writer.writerow(rows[ts])
    os.replace(tmp, path)
    return len(rows), len(anchors)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inst", default="BTC-USDT-SWAP")
    ap.add_argument("--start", default="2020-01", help="first month, YYYY-MM (UTC)")
    ap.add_argument("--end", default=None, help="last month, YYYY-MM (default: current month)")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--rate", type=float, default=9.0, help="requests per second (limit is 10)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    now = datetime.now(timezone.utc)
    now_ms = int(now.timestamp() * 1000) // MIN_MS * MIN_MS
    y, m = [int(x) for x in args.start.split("-")]
    ey, em = [int(x) for x in args.end.split("-")] if args.end else (now.year, now.month)
    limiter = RateLimiter(args.rate)
    total = 0
    t0 = time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        while (y, m) <= (ey, em):
            current = (y, m) == (now.year, now.month)
            for attempt in range(3):
                try:
                    res = download_month(args.inst, y, m, args.out, limiter, pool, now_ms)
                    break
                except Exception as exc:
                    print("%04d-%02d attempt %d failed: %s" % (y, m, attempt + 1, exc), flush=True)
                    res = "failed"
                    time.sleep(20)
            if res is None:
                print("%04d-%02d already present, skipped" % (y, m), flush=True)
            elif res != "failed":
                total += res[0]
                print("%04d-%02d rows=%d requests=%d elapsed=%.0fs%s" % (
                    y, m, res[0], res[1], time.time() - t0, " (partial month)" if current else ""), flush=True)
            y, m = y + (m == 12), m % 12 + 1
    print("ALL DONE rows=%d elapsed=%.0fs" % (total, time.time() - t0), flush=True)


if __name__ == "__main__":
    sys.exit(main())
