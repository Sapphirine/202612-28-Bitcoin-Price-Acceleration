"""The same trend-turn rule on larger bars: does the edge per trade grow faster than the fee?

For every bar size the rule is the plain one: enter at the open after a close crosses the MA20, leave at the
open after a close crosses back. No model is involved, so nothing here is fitted.

    python -m analysis.timeframes --raw 'data/raw/*.csv.gz' --out results/timeframes.json
"""
import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from analysis.build_local import read_raw
from btcx.config import PRESETS
from btcx.events import add_outcomes, detect_events
from btcx.indicators import regularize, resample

BARS = (1, 3, 5, 15, 30, 60, 120, 240, 720, 1440)


def light_indicators(df, p):
    out = df.copy()
    c, h, l = out["close"], out["high"], out["low"]
    out["ma20"] = c.rolling(p.ma).mean()
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    out["atr"] = tr.rolling(p.atr_n).mean()
    return out


def stats(ev, fee_rt):
    g = ev["gross_ret"].to_numpy()
    n = len(g)
    net = g - fee_rt
    return dict(trades=n, gross_bps=1e4 * g.mean(), t_stat=g.mean() / (g.std(ddof=1) / np.sqrt(n)) if n > 2 else np.nan,
                net_bps=1e4 * net.mean(), win_net=float((net > 0).mean()), win_gross=float((g > 0).mean()),
                payoff=float(-g[g > 0].mean() / g[g <= 0].mean()) if (g > 0).any() and (g <= 0).any() else np.nan,
                total_gross_pct=100 * g.sum(), total_net_pct=100 * net.sum(), bars=float(ev["bars_held"].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fee-bps", type=float, default=10.0, help="round-trip cost in bps")
    args = ap.parse_args()
    base = regularize(read_raw(args.raw))
    rows = []
    for m in BARS:
        p = replace(PRESETS["trend"], ages=(), bar_min=m, max_hold=10**6)
        df = light_indicators(resample(base, m), p)
        ev = add_outcomes(detect_events(df, p), df, p)
        ev = ev[(ev["closed"] == 1) & (ev["i"] >= 100)]
        ev = ev.assign(year=pd.to_datetime(ev["ts"], unit="ms").dt.year)
        natr = float(np.nanmedian(1e4 * df["atr"] / df["close"]))
        row = dict(bar_min=m, atr_bps=natr, fee_in_atr=args.fee_bps / natr, **stats(ev, args.fee_bps / 1e4))
        row["long"] = stats(ev[ev["dir"] > 0], args.fee_bps / 1e4)
        row["short"] = stats(ev[ev["dir"] < 0], args.fee_bps / 1e4)
        row["by_year"] = {int(y): stats(g, args.fee_bps / 1e4) for y, g in ev.groupby("year")}
        rows.append(row)
        print("%5d min  ATR %6.1f bps  trades %7d  gross %+7.2f bps (t %+5.2f)  net %+7.2f  win(net) %.3f  payoff %.2f  "
              "hold %5.1f bars | long %+7.2f  short %+7.2f | years>0: %d/%d" % (
                  m, natr, row["trades"], row["gross_bps"], row["t_stat"], row["net_bps"], row["win_net"], row["payoff"],
                  row["bars"], row["long"]["gross_bps"], row["short"]["gross_bps"],
                  sum(v["gross_bps"] > 0 for v in row["by_year"].values()), len(row["by_year"])), flush=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
