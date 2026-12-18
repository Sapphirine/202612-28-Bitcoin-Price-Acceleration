"""Short-term reversal: after an unusually large move, does price come back, and by enough to pay the fee?

Momentum (following a move) and reversal (fading it) are the same measurement with opposite signs. This script
makes it at every horizon from five minutes to a day on the 1-minute history:

profile   correlation between one k-minute return and the next, and what follows the largest 1% of k-minute
          moves, in non-overlapping blocks.
trades    the reversal trade itself. At every minute the last k-minute return is compared with the standard
          deviation of k-minute returns over the previous 30 days (nothing from the future). When it first
          exceeds Z standard deviations the move is faded with a market order at the next open and the position
          is closed after h minutes. A new signal is not taken until the last trade is over. Results are shown
          before and after the taker fee, by direction, by year, and for the years the thresholds never saw.

    python -m analysis.reversal --raw 'data/raw/*.csv.gz' --out results/reversal.json
"""
import argparse
import json
import math

import numpy as np
import pandas as pd

from analysis.build_local import read_raw
from btcx.indicators import regularize

FEE_BPS = 10.0
HORIZONS = (5, 15, 30, 60, 120, 240, 480, 1_440)
ZS = (2.0, 3.0, 4.0, 5.0)
LOOKBACK = 30 * 1_440
TEST_FROM = pd.Timestamp("2024-01-01").value // 10 ** 6


def stats(r, extra=None):
    n = len(r)
    if n < 8:
        return dict(n=int(n))
    se = r.std(ddof=1) / math.sqrt(n)
    out = dict(n=int(n), gross_bps=round(float(r.mean()), 2), net_bps=round(float(r.mean() - FEE_BPS), 2),
               t_gross=round(float(r.mean() / se), 2) if se > 0 else None, t_net=round(float((r.mean() - FEE_BPS) / se), 2) if se > 0 else None,
               right=round(float((r > 0).mean()), 4), median_bps=round(float(np.median(r)), 2))
    if extra:
        out.update(extra)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = regularize(read_raw(args.raw))
    ts = base["ts"].to_numpy()
    p = 1e4 * np.log(base["close"].to_numpy())
    po = 1e4 * np.log(base["open"].to_numpy())
    n = len(p)
    year = pd.to_datetime(ts, unit="ms").year.to_numpy()
    report = {"fee_bps": FEE_BPS, "first": str(pd.to_datetime(ts[0], unit="ms")), "last": str(pd.to_datetime(ts[-1], unit="ms")),
              "profile": [], "trades": []}

    for k in (1, 2) + HORIZONS:
        x = p[k::k][:-1] - p[:-k:k][:-1]
        y = p[2 * k::k] - p[k:-k:k]
        m = min(len(x), len(y))
        x, y = x[:m], y[:m]
        rho = float(np.corrcoef(x, y)[0, 1])
        big = np.abs(x) >= np.quantile(np.abs(x), 0.99)
        cont = np.sign(x[big]) * y[big]
        report["profile"].append(dict(minutes=k, blocks=int(m), correlation=round(rho, 4),
                                      t=round(rho * math.sqrt(m - 2) / math.sqrt(1 - rho * rho), 1),
                                      largest_1pct_move_bps=round(float(np.abs(x[big]).mean()), 1),
                                      next_move_in_same_direction_bps=round(float(cont.mean()), 2),
                                      t_next=round(float(cont.mean() / (cont.std(ddof=1) / math.sqrt(big.sum()))), 1),
                                      continues_share=round(float((cont > 0).mean()), 4)))

    for k in HORIZONS:
        r = np.zeros(n)
        r[k:] = p[k:] - p[:-k]
        # standard deviation of k-minute returns over the previous 30 days, known at each minute
        sd = pd.Series(r).rolling(LOOKBACK, min_periods=LOOKBACK // 2).std().shift(1).to_numpy()
        z = np.where(sd > 0, r / np.where(sd > 0, sd, 1.0), 0.0)
        for zmin in ZS:
            hit = np.flatnonzero((np.abs(z) >= zmin) & np.isfinite(sd))
            for hold in sorted({max(5, k // 2), k, 2 * k}):
                rows, free = [], -1
                for i in hit:
                    if i < free or i + 1 + hold >= n:
                        continue
                    rows.append(i)
                    free = i + 1 + hold
                if len(rows) < 8:
                    continue
                rows = np.asarray(rows)
                side = -np.sign(z[rows])                              # fade the move
                res = side * (p[rows + hold] - po[rows + 1])          # in at the next open, out at the close h minutes on
                row = dict(move_minutes=k, z=zmin, hold_minutes=hold, move_bps=round(float(np.abs(r[rows]).mean()), 1),
                           per_year=round(len(rows) / ((ts[-1] - ts[0]) / (365.25 * 86.4e6)), 1), **stats(res))
                row["after_a_fall_buy"] = stats(res[side > 0])
                row["after_a_rise_sell"] = stats(res[side < 0])
                row["by_year"] = {int(yr): stats(res[year[rows] == yr]) for yr in np.unique(year[rows])}
                row["before_2024"] = stats(res[ts[rows] < TEST_FROM])
                row["from_2024"] = stats(res[ts[rows] >= TEST_FROM])
                report["trades"].append(row)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)

    print("what follows a k-minute move (non-overlapping blocks):")
    for q in report["profile"]:
        print("  %5d min: correlation %+.4f (t %+5.1f); after the largest 1%% (%4.0f bps) the next block goes %+7.2f bps the same way (t %+.1f), same way %.1f%% of the time" % (
            q["minutes"], q["correlation"], q["t"], q["largest_1pct_move_bps"], q["next_move_in_same_direction_bps"], q["t_next"], 100 * q["continues_share"]))
    print("\nfading a move of Z standard deviations (taker fee %.0f bps):" % FEE_BPS)
    print("  move    Z  hold      n  /year  move bps |  gross    net  t(net) right | buy after fall  sell after rise | before 2024   from 2024")
    for t in report["trades"]:
        a, b, c, d = t["after_a_fall_buy"], t["after_a_rise_sell"], t["before_2024"], t["from_2024"]
        print("  %4dm %4.1f %5dm %6d %6.1f %8.0f | %+6.1f %+6.1f %+6.1f %5.1f%% | %+7.1f (%5d)  %+7.1f (%5d) | %+6.1f (%4d) %+6.1f (%4d)" % (
            t["move_minutes"], t["z"], t["hold_minutes"], t["n"], t["per_year"], t["move_bps"], t["gross_bps"], t["net_bps"], t["t_net"] or 0,
            100 * t["right"], a.get("gross_bps", float("nan")), a["n"], b.get("gross_bps", float("nan")), b["n"],
            c.get("net_bps", float("nan")), c["n"], d.get("net_bps", float("nan")), d["n"]))


if __name__ == "__main__":
    main()
