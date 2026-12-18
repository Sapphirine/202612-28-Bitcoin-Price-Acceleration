"""Write history.parquet (warm-up candles) and messages.jsonl (collector messages) for the local stream test."""
import glob
import json
import sys

import pandas as pd

from btcx.config import RAW_COLUMNS

raw_glob, work, bars = sys.argv[1], sys.argv[2], int(sys.argv[3])
raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(raw_glob))[-2:]], ignore_index=True)
raw = raw.sort_values("ts").reset_index(drop=True)
cut = len(raw) - bars
raw.iloc[cut - 3400:cut][RAW_COLUMNS].to_parquet("%s/history.parquet" % work, index=False)
with open("%s/messages.jsonl" % work, "w") as fh:
    for bar in raw.iloc[cut:].itertuples():
        base = {"inst": "BTC-USDT-SWAP", "ts": int(bar.ts)}
        ext = bar.high if bar.close >= bar.open else bar.low
        steps = [
            dict(base, open=bar.open, high=bar.open, low=bar.open, close=bar.open, vol=0.0, vol_ccy=0.0, vol_quote=0.0, confirm=0),
            dict(base, open=bar.open, high=max(bar.open, ext), low=min(bar.open, ext), close=ext, vol=bar.vol / 2,
                 vol_ccy=bar.vol_ccy / 2, vol_quote=bar.vol_quote / 2, confirm=0),
            dict(base, open=bar.open, high=bar.high, low=bar.low, close=bar.close, vol=bar.vol, vol_ccy=bar.vol_ccy,
                 vol_quote=bar.vol_quote, confirm=1),
        ]
        for j, msg in enumerate(steps):
            msg["recv_ms"] = int(bar.ts) + 20_000 * (j + 1)
            fh.write(json.dumps(msg) + "\n")
print("history bars: 3400   replay bars: %d   messages: %d" % (bars, 3 * bars))
