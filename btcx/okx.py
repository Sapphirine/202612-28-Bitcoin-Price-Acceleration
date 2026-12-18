"""Minimal OKX REST client (standard library only) used to warm up the live buffer."""
import json
import time
import urllib.request

import pandas as pd

from .config import RAW_COLUMNS

HISTORY_URL = "https://www.okx.com/api/v5/market/history-candles"


def fetch_recent(inst, bars=3400, pause=0.12):
    """Return the most recent finished 1-minute candles, oldest first."""
    rows, cursor = {}, None
    while len(rows) < bars:
        url = "%s?instId=%s&bar=1m&limit=100" % (HISTORY_URL, inst)
        if cursor is not None:
            url += "&after=%d" % cursor
        last_error = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "e6893-btc-project/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    body = json.loads(resp.read())
                if body.get("code") == "0":
                    break
                last_error = body.get("msg")
            except Exception as exc:
                last_error = repr(exc)
            time.sleep(0.5 * 2 ** attempt)
        else:
            raise RuntimeError("OKX request failed: %s" % last_error)
        data = body["data"]
        if not data:
            break
        for c in data:
            if c[8] == "1":
                rows[int(c[0])] = [int(c[0])] + [float(x) for x in c[1:8]]
        cursor = min(int(c[0]) for c in data)
        time.sleep(pause)
    ordered = [rows[k] for k in sorted(rows)][-bars:]
    return pd.DataFrame(ordered, columns=RAW_COLUMNS)
