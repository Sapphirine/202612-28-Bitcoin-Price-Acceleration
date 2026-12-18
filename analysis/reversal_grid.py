"""How robust is the reversal after an extreme move? A grid chosen on one period and judged on another.

The trade: when the k-minute return exceeds Z standard deviations (of the previous 30 days), fade it with a
market order at the next open. Leave after a holding time, at a target (a fraction of the move retraced) or at a
stop (a fraction of the move added against the trade), whichever comes first. One position at a time.

Every combination is measured on the design years (2020-2022) and on the test years (2023 onwards). The
combinations are ranked on the design years alone, and the report shows what the best of them did afterwards,
next to the picture over the whole grid: how many are positive after fees in each period, and how the result
changes with the size of the move.

Tail risk is reported for each: the worst trade, the share of trades that lose more than 3% (30% of the margin
at ten times leverage), and the deepest drawdown.

    python -m analysis.reversal_grid --raw 'data/raw/*.csv.gz' --out results/reversal_grid.json
"""
import argparse
import json
import math

import numpy as np
import pandas as pd
from numba import njit

from analysis.build_local import read_raw
from btcx.indicators import regularize

FEE_BPS = 10.0
MOVES = (60, 90, 120, 180, 240, 360, 480)
ZS = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0)
HOLDS = (0.25, 0.5, 1.0)                 # of the length of the move
TARGETS = (0.0, 0.33, 0.5)               # fraction of the move retraced; 0 = none
STOPS = (0.0, 0.5, 1.0)                  # fraction of the move against the trade; 0 = none
LOOKBACK = 30 * 1_440
TEST_FROM = pd.Timestamp("2023-01-01").value // 10 ** 6


@njit(cache=True)
def trade(o, h, l, c, z, move, zmin, hold, target, stop):
    """Entries at the first minute with |z| >= zmin when flat; returns entry index, side and result in bps."""
    n = c.size
    cap = n // max(hold, 1) + 2
    at = np.empty(cap, np.int64)
    sd = np.empty(cap, np.float64)
    res = np.empty(cap, np.float64)
    k = 0
    i = 0
    while i < n - hold - 2:
        if abs(z[i]) < zmin:
            i += 1
            continue
        s = -1.0 if z[i] > 0 else 1.0
        e = o[i + 1]
        size = abs(move[i])
        r = 0.0
        done = False
        j = i + 1
        end = i + 1 + hold
        while j < end:
            adverse = e - l[j] if s > 0 else h[j] - e
            favour = h[j] - e if s > 0 else e - l[j]
            if stop > 0 and adverse >= stop * size:
                r = -stop * size
                done = True
                break
            if target > 0 and favour >= target * size:
                r = target * size
                done = True
                break
            j += 1
        if not done:
            r = s * (c[end - 1] - e)
            j = end - 1
        at[k] = i
        sd[k] = s
        res[k] = r
        k += 1
        i = j + 1
    return at[:k], sd[:k], res[:k]


def stats(r):
    n = len(r)
    if n < 20:
        return dict(n=int(n))
    net = r - FEE_BPS
    se = r.std(ddof=1) / math.sqrt(n)
    eq = np.concatenate([[0.0], np.cumsum(net)])
    return dict(n=int(n), right=round(float((r > 0).mean()), 4), gross_bps=round(float(r.mean()), 2), net_bps=round(float(net.mean()), 2),
                t_net=round(float(net.mean() / se), 2) if se > 0 else 0.0, worst_bps=round(float(r.min()), 0),
                lose_over_3pct=round(float((r <= -300).mean()), 4), max_drawdown_bps=round(float((np.maximum.accumulate(eq) - eq).max()), 0),
                total_net_bps=round(float(net.sum()), 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = regularize(read_raw(args.raw))
    ts = base["ts"].to_numpy()
    o, h, l, c = (1e4 * np.log(base[k].to_numpy()) for k in ("open", "high", "low", "close"))
    n = len(c)
    years_design = (TEST_FROM - ts[0]) / (365.25 * 86.4e6)
    years_test = (ts[-1] - TEST_FROM) / (365.25 * 86.4e6)
    rows = []
    for k in MOVES:
        r = np.zeros(n)
        r[k:] = c[k:] - c[:-k]
        sd = pd.Series(r).rolling(LOOKBACK, min_periods=LOOKBACK // 2).std().shift(1).to_numpy()
        z = np.where(np.isfinite(sd) & (sd > 0), r / np.where(sd > 0, sd, 1.0), 0.0)
        for zmin in ZS:
            for hf in HOLDS:
                for tg in TARGETS:
                    for st in STOPS:
                        at, side, res = trade(o, h, l, c, z, r, zmin, int(k * hf), tg, st)
                        d = ts[at] < TEST_FROM
                        rows.append(dict(move_minutes=k, z=zmin, hold_minutes=int(k * hf), target=tg, stop=st,
                                         move_bps=round(float(np.abs(r[at]).mean()), 0) if len(at) else None,
                                         design=stats(res[d]), test=stats(res[~d]),
                                         test_buy=stats(res[~d & (side > 0)]), test_sell=stats(res[~d & (side < 0)]),
                                         per_year_test=round(float((~d).sum() / years_test), 1)))
    ok = [x for x in rows if x["design"].get("n", 0) >= 60 and x["test"].get("n", 0) >= 60]
    by_design = sorted(ok, key=lambda x: -x["design"]["t_net"])
    report = {"fee_bps": FEE_BPS, "design_years": round(years_design, 2), "test_years": round(years_test, 2), "combinations": len(rows),
              "with_60_trades_in_both": len(ok),
              "positive_after_fee": {"design": sum(x["design"]["net_bps"] > 0 for x in ok), "test": sum(x["test"]["net_bps"] > 0 for x in ok),
                                     "both": sum(x["design"]["net_bps"] > 0 and x["test"]["net_bps"] > 0 for x in ok)},
              "rank_correlation_design_test": round(float(pd.Series([x["design"]["net_bps"] for x in ok]).corr(
                  pd.Series([x["test"]["net_bps"] for x in ok]), method="spearman")), 3),
              "best_on_design": by_design[:15], "by_size": [], "all": rows}
    plain = [x for x in ok if x["target"] == 0 and x["stop"] == 0 and x["hold_minutes"] * 2 == x["move_minutes"]]
    for zmin in ZS:
        sub = [x for x in plain if x["z"] == zmin]
        if sub:
            report["by_size"].append(dict(z=zmin, settings=len(sub), design_net=round(float(np.mean([x["design"]["net_bps"] for x in sub])), 2),
                                          test_net=round(float(np.mean([x["test"]["net_bps"] for x in sub])), 2),
                                          test_right=round(float(np.mean([x["test"]["right"] for x in sub])), 4)))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)

    print("%d combinations, %d with at least 60 trades in both periods" % (len(rows), len(ok)))
    print("positive after fees: design %d, test %d, both %d; rank correlation of design and test results %+.2f" % (
        report["positive_after_fee"]["design"], report["positive_after_fee"]["test"], report["positive_after_fee"]["both"],
        report["rank_correlation_design_test"]))
    print("\nplain fade, hold half the move, averaged over the move lengths:")
    for b in report["by_size"]:
        print("   %.1f sd: design %+6.1f, test %+6.1f bps after fees, right %.1f%% in the test years (%d move lengths)" % (
            b["z"], b["design_net"], b["test_net"], 100 * b["test_right"], b["settings"]))
    print("\nthe fifteen best on the design years, and what they did afterwards:")
    print("   move    Z   hold target stop |  design: n   net     t | test: n  /yr  right    net     t   worst  >3% loss  drawdown | buy    sell")
    for x in by_design[:15]:
        d, t = x["design"], x["test"]
        print("   %4dm %4.1f %5dm  %4.2f %4.2f | %9d %+6.1f %+5.1f | %7d %4.0f %5.1f%% %+6.1f %+5.1f %+7.0f %7.1f%% %9.0f | %+6.1f %+6.1f" % (
            x["move_minutes"], x["z"], x["hold_minutes"], x["target"], x["stop"], d["n"], d["net_bps"], d["t_net"], t["n"], x["per_year_test"],
            100 * t["right"], t["net_bps"], t["t_net"], t["worst_bps"], 100 * t["lose_over_3pct"], t["max_drawdown_bps"],
            x["test_buy"].get("net_bps", float("nan")), x["test_sell"].get("net_bps", float("nan"))))


if __name__ == "__main__":
    main()
