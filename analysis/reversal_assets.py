"""The fade of an extreme move on several instruments, and whether it depends on the larger trend.

Same rule as ``analysis.reversal_risk``: the move over the last 2, 4 or 8 hours is at least Z standard deviations
of the previous 30 days; fade it at the next open, hold half the length of the move, no stop, one position at a
time. Every trade is tagged by the return of the 30 days before it: a buy after a fall in a rising market and a
sell after a rise in a falling market are "with the larger trend".

    python -m analysis.reversal_assets --raw 'minute/*_1m.npz' --out results/reversal_assets.json
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd

from analysis.playbook import load
from analysis.reversal_risk import FEE_BPS, LOOKBACK, MOVES, fade

TREND = 30 * 1_440


def stats(r, week):
    n = len(r)
    if n < 15:
        return dict(n=int(n))
    net = r - FEE_BPS
    mean = float(net.mean())
    sums = pd.Series(net - mean).groupby(week).sum().to_numpy()
    se = math.sqrt(float((sums ** 2).sum())) / n
    return dict(n=int(n), right=round(float((r > 0).mean()), 4), net_bps=round(mean, 2), t_net=round(mean / se, 2) if se > 0 else 0.0,
                worst_bps=round(float(r.min()), 0), lose_over_3pct=round(float((r <= -300).mean()), 4))


def trades(path, zmin):
    base = load(path)
    ts = base["ts"].to_numpy()
    o, h, l, c = (1e4 * np.log(base[k].to_numpy()) for k in ("open", "high", "low", "close"))
    n = len(c)
    z = np.zeros((len(MOVES), n))
    move = np.zeros((len(MOVES), n))
    for a, k in enumerate(MOVES):
        move[a, k:] = c[k:] - c[:-k]
        sd = pd.Series(move[a]).rolling(LOOKBACK, min_periods=LOOKBACK // 2).std().shift(1).to_numpy()
        z[a] = np.where(np.isfinite(sd) & (sd > 0), move[a] / np.where(sd > 0, sd, 1.0), 0.0)
    holds = np.asarray([k // 2 for k in MOVES], dtype=np.int64)
    at, side, res, mae, out, hit = fade(o, h, l, c, z, move, holds, zmin, 0.0, 0, 0.0)
    ok = at - 1 - TREND >= 0
    at, side, res = at[ok], side[ok], res[ok]
    big = c[at - 1] - c[at - 1 - TREND]
    return pd.DataFrame({"ts": ts[at], "exit_ts": ts[out[ok]], "side": side, "res": res, "worst": mae[ok], "with_trend": np.sign(big) == side,
                         "trend_bps": big})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="glob of minute npz files, or one csv glob with --name")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trades", default=None, help="parquet for every trade at 5 sd (for the account-level test)")
    args = ap.parse_args()
    files = [args.raw] if args.name else sorted(glob.glob(args.raw))
    report = {"fee_bps": FEE_BPS, "moves_minutes": list(MOVES), "larger_trend": "sign of the return of the 30 days before the trade", "levels": {}}
    for zmin in (4.0, 5.0, 6.0):
        lv, pool = {}, []
        for path in files:
            name = args.name or os.path.basename(path).split("-")[0]
            t = trades(path, zmin).assign(inst=name)
            pool.append(t)
            week = t["ts"] // (7 * 86_400_000)
            lv[name] = {"first": str(pd.to_datetime(t["ts"].min(), unit="ms"))[:10] if len(t) else None,
                        "all": stats(t["res"].to_numpy(), week), "buy_after_a_fall": stats(t["res"][t["side"] > 0].to_numpy(), week[t["side"] > 0]),
                        "sell_after_a_rise": stats(t["res"][t["side"] < 0].to_numpy(), week[t["side"] < 0]),
                        "with_the_larger_trend": stats(t["res"][t["with_trend"]].to_numpy(), week[t["with_trend"]]),
                        "against_the_larger_trend": stats(t["res"][~t["with_trend"]].to_numpy(), week[~t["with_trend"]]),
                        "with_trend_by_year": {int(y): stats(g["res"].to_numpy(), g["ts"] // (7 * 86_400_000))
                                               for y, g in t[t["with_trend"]].groupby(pd.to_datetime(t[t["with_trend"]]["ts"], unit="ms").dt.year)}}
        if args.trades and zmin == 5.0:
            pd.concat(pool, ignore_index=True).to_parquet(args.trades)
        if len(pool) > 1:
            t = pd.concat(pool, ignore_index=True)
            week = t["ts"] // (7 * 86_400_000)                    # all instruments share the week: one cluster
            lv["pooled"] = {"all": stats(t["res"].to_numpy(), week), "with_the_larger_trend": stats(t["res"][t["with_trend"]].to_numpy(), week[t["with_trend"]]),
                            "against_the_larger_trend": stats(t["res"][~t["with_trend"]].to_numpy(), week[~t["with_trend"]]),
                            "pooled_without_BTC": stats(t["res"][t["inst"] != "BTC"].to_numpy(), week[t["inst"] != "BTC"])}
        report["levels"]["%g" % zmin] = lv
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    for zk, lv in report["levels"].items():
        print("\nmoves of at least %s sd: after fees, all | with the larger trend | against it | buy after a fall | sell after a rise" % zk)
        for name, r in lv.items():
            cells = [r.get(k, {}) for k in ("all", "with_the_larger_trend", "against_the_larger_trend", "buy_after_a_fall", "sell_after_a_rise")]
            print("   %-8s " % name + " | ".join("%+6.1f (n %4d, %2.0f%%, t %+4.1f)" % (c["net_bps"], c["n"], 100 * c["right"], c["t_net"]) if "net_bps" in c
                                              else "n %d" % c.get("n", 0) for c in cells))
            if "with_trend_by_year" in r:
                print("            with the trend by year: " + " ".join("%d:%s" % (y, "%+.0f(%d)" % (v["net_bps"], v["n"]) if "net_bps" in v else "n%d" % v["n"])
                                                                        for y, v in r["with_trend_by_year"].items()))


if __name__ == "__main__":
    main()
