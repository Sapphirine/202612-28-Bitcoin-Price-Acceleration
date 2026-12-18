#!/usr/bin/env python3
"""Download OKX 1-second candles into daily gzip CSV files, newest day first.

The exchange keeps 1-second candles for a few months only. They show what happens inside the minute in
which a breakout prints, which the 1-minute history cannot. Same endpoint and rate limit as okx_history.py
(300 candles per request). With --upload every finished day is moved to a Cloud Storage folder. The machine
needs an external address (Cloud Shell, a laptop, a VM with a public IP).

    python3 okx_seconds.py --inst BTC-USDT-SWAP --days 120 --out data/raw_1s
"""
import argparse
import csv
import gzip
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import json
import urllib.error
import urllib.request

BASE = "https://www.okx.com/api/v5/market/history-candles"
PAGE = 300
SEC_MS = 1000
DAY_MS = 86_400_000
COLUMNS = ["ts", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote"]


class RateLimiter:
    def __init__(self, rate):
        import threading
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
    """Return up to 300 one-second candles with ts < after_ms (newest first)."""
    url = "%s?instId=%s&bar=1s&limit=%d&after=%d" % (BASE, inst, PAGE, after_ms)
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
        except Exception as exc:
            last = repr(exc)
        time.sleep(min(30.0, 0.5 * (2 ** attempt)))
    raise RuntimeError("giving up on %s (%s)" % (url, last))


def download_day(inst, day_ms, out_dir, limiter, pool):
    day = datetime.fromtimestamp(day_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    path = os.path.join(out_dir, "%s_1s_%s.csv.gz" % (inst, day))
    anchors = list(range(day_ms + PAGE * SEC_MS, day_ms + DAY_MS + PAGE * SEC_MS, PAGE * SEC_MS))
    rows = {}
    for page in pool.map(lambda a: fetch_page(inst, a, limiter), anchors):
        for c in page:
            ts = int(c[0])
            if day_ms <= ts < day_ms + DAY_MS and c[8] == "1":
                rows[ts] = c[:8]
    if not rows:
        return path, 0
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for ts in sorted(rows):
            writer.writerow(rows[ts])
    os.replace(tmp, path)
    return path, len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inst", default="BTC-USDT-SWAP")
    ap.add_argument("--days", type=int, default=120, help="number of complete UTC days, counted back from yesterday")
    ap.add_argument("--out", default="data/raw_1s")
    ap.add_argument("--upload", default=None, help="gs:// folder to copy each finished day to")
    ap.add_argument("--rate", type=float, default=9.0)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    limiter = RateLimiter(args.rate)
    have = set()
    if args.upload:
        listing = subprocess.run(["gcloud", "storage", "ls", args.upload.rstrip("/") + "/"], capture_output=True, text=True)
        have = {os.path.basename(line.strip()) for line in listing.stdout.splitlines()}
    total, t0 = 0, time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        for back in range(1, args.days + 1):
            day = today - timedelta(days=back)
            name = "%s_1s_%s.csv.gz" % (args.inst, day.strftime("%Y-%m-%d"))
            if name in have or os.path.exists(os.path.join(args.out, name)):
                continue
            path, n = download_day(args.inst, int(day.timestamp() * 1000), args.out, limiter, pool)
            if n == 0:
                print("%s: no data, the exchange history ends here" % day.strftime("%Y-%m-%d"), flush=True)
                break
            total += n
            if args.upload:
                subprocess.run(["gcloud", "storage", "cp", path, args.upload.rstrip("/") + "/"], check=True, capture_output=True)
                os.remove(path)
            print("%s rows=%d elapsed=%.0fs" % (day.strftime("%Y-%m-%d"), n, time.time() - t0), flush=True)
    print("ALL DONE rows=%d elapsed=%.0fs" % (total, time.time() - t0), flush=True)


if __name__ == "__main__":
    sys.exit(main())
