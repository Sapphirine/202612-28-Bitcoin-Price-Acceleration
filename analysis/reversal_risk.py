"""What the reversal trade costs in risk, and what a stop, a confirmation and the position size do to it.

One rule is fixed here (it comes from the grid in ``analysis.reversal_grid``): the move over the last 2, 4 or 8
hours is at least Z standard deviations of the previous 30 days; fade it at the next open with a market order
and hold for half the length of the move. One position at a time.

Reported for the design years (2020-2022) and the test years (2023 onwards):

  * the plain trade by year and by side;
  * how far the price goes against the trade before the exit (the worst point of every trade);
  * a stop at a fixed distance, with and without a pause after it, and what it does to the result;
  * waiting for the first sign of a turn before entering;
  * the account: growth, deepest drawdown and worst trade for several position sizes (position / account).

    python -m analysis.reversal_risk --raw 'data/raw/*.csv.gz' --out results/reversal_risk.json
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
MOVES = (120, 240, 480)
ZS = (4.0, 5.0, 6.0)
STOPS = (0.0, 30.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0)      # bps of price; 0 = none
TURNS = (0.0, 0.05, 0.1, 0.2)                                     # wait until this share of the move is retraced; 0 = enter at once
SIZES = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)                           # position / account
LOOKBACK = 30 * 1_440
TEST_FROM = pd.Timestamp("2023-01-01").value // 10 ** 6
TREND = 30 * 1_440
LIQUIDATION_BPS = 950.0                                           # ten times leverage: the position is closed by the exchange near here


@njit(cache=True)
def fade(o, h, l, c, z, move, holds, zmin, stop, pause, turn, ok_buy=None, ok_sell=None):
    """z, move: (K, n). Returns entry index, side, result (bps), worst point against the trade (bps), exit index, stopped.
    ok_buy / ok_sell: where a buy or a sell is allowed (for example only with the larger trend)."""
    K, n = z.shape
    cap = n // 30 + 2
    at = np.empty(cap, np.int64)
    out = np.empty(cap, np.int64)
    sd = np.empty(cap, np.float64)
    res = np.empty(cap, np.float64)
    mae = np.empty(cap, np.float64)
    hit = np.empty(cap, np.bool_)
    m = 0
    i = 0
    last = n - holds.max() - 3
    while i < last and m < cap:
        q = -1
        for a in range(K):
            if abs(z[a, i]) >= zmin and (q < 0 or abs(z[a, i]) > abs(z[q, i])):
                q = a
        if q < 0:
            i += 1
            continue
        s = -1.0 if z[q, i] > 0 else 1.0
        if (s > 0 and ok_buy is not None and not ok_buy[i]) or (s < 0 and ok_sell is not None and not ok_sell[i]):
            i += 1
            continue
        size = abs(move[q, i])
        hold = holds[q]
        start = i + 1
        if turn > 0:                                   # wait for the first sign of a turn
            ext = c[i]
            start = -1
            for j in range(i + 1, i + 1 + hold):
                if s > 0:
                    ext = min(ext, l[j])
                    if c[j] - ext >= turn * size:
                        start = j + 1
                        break
                else:
                    ext = max(ext, h[j])
                    if ext - c[j] >= turn * size:
                        start = j + 1
                        break
            if start < 0:
                i += hold
                continue
        e = o[start]
        end = start + hold
        worst = 0.0
        r = 0.0
        done = False
        j = start
        while j < end:
            adverse = e - l[j] if s > 0 else h[j] - e
            if adverse > worst:
                worst = adverse
            if stop > 0 and adverse >= stop:
                r = -stop
                done = True
                break
            j += 1
        if not done:
            j = end - 1
            r = s * (c[j] - e)
        at[m] = start
        out[m] = j
        sd[m] = s
        res[m] = r
        mae[m] = worst
        hit[m] = done
        m += 1
        i = j + 1 + (pause if done else 0)
    return at[:m], sd[:m], res[:m], mae[:m], out[:m], hit[:m]


def stats(r, years=None):
    n = len(r)
    if n < 10:
        return dict(n=int(n))
    net = r - FEE_BPS
    se = r.std(ddof=1) / math.sqrt(n)
    eq = np.concatenate([[0.0], np.cumsum(net)])
    d = dict(n=int(n), right=round(float((r > 0).mean()), 4), beats_fee=round(float((net > 0).mean()), 4), gross_bps=round(float(r.mean()), 2),
             net_bps=round(float(net.mean()), 2), t_net=round(float(net.mean() / se), 2) if se > 0 else 0.0,
             median_bps=round(float(np.median(r)), 1), worst_bps=round(float(r.min()), 0), best_bps=round(float(r.max()), 0),
             lose_over_1pct=round(float((r <= -100).mean()), 4), lose_over_3pct=round(float((r <= -300).mean()), 4),
             max_drawdown_bps=round(float((np.maximum.accumulate(eq) - eq).max()), 0), total_net_bps=round(float(net.sum()), 0))
    if years:
        d["per_year"] = round(n / years, 1)
    return d


def account(r, size):
    """Compounded account when every trade uses position = size x account (result r in bps of price, fee included)."""
    step = 1.0 + size * (r - FEE_BPS) / 1e4
    ruined = bool((step <= 0).any())
    step = np.maximum(step, 1e-9)
    eq = np.concatenate([[1.0], np.cumprod(step)])
    dd = 1.0 - eq / np.maximum.accumulate(eq)
    return dict(position_over_account=size, final_multiple=round(float(eq[-1]), 3), max_drawdown=round(float(dd.max()), 4),
                worst_trade=round(float(size * (r.min() - FEE_BPS) / 1e4), 4), average_trade=round(float(size * (r.mean() - FEE_BPS) / 1e4), 5),
                wiped_out=ruined)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--brief", action="store_true", help="print only the part with the larger trend")
    args = ap.parse_args()
    base = regularize(read_raw(args.raw))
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
    year = pd.to_datetime(ts, unit="ms").year.to_numpy()
    span = {"design": (TEST_FROM - ts[0]) / (365.25 * 86.4e6), "test": (ts[-1] - TEST_FROM) / (365.25 * 86.4e6)}
    report = {"fee_bps": FEE_BPS, "moves_minutes": list(MOVES), "hold": "half the length of the move", "first": str(pd.to_datetime(ts[0], unit="ms")),
              "last": str(pd.to_datetime(ts[-1], unit="ms")), "design_years": round(span["design"], 2), "test_years": round(span["test"], 2),
              "liquidation_bps_at_10x": LIQUIDATION_BPS, "levels": {}}
    for zmin in ZS:
        at, side, res, mae, out, hit = fade(o, h, l, c, z, move, holds, zmin, 0.0, 0, 0.0)
        design = ts[at] < TEST_FROM
        lv = {"move_bps_median": round(float(np.median(np.abs(move[:, at - 1]).max(axis=0))), 0),
              "plain": {"design": stats(res[design], span["design"]), "test": stats(res[~design], span["test"]), "all": stats(res)},
              "by_side": {p: {"buy_after_a_fall": stats(res[m & (side > 0)]), "sell_after_a_rise": stats(res[m & (side < 0)])}
                          for p, m in (("design", design), ("test", ~design))},
              "by_year": {int(y): {"all": stats(res[year[at] == y]), "buy_after_a_fall": stats(res[(year[at] == y) & (side > 0)]),
                                   "sell_after_a_rise": stats(res[(year[at] == y) & (side < 0)])} for y in np.unique(year[at])},
              "worst_point_against_the_trade_bps": {
                  "quantiles": {str(q): round(float(np.quantile(mae, q)), 0) for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)},
                  "of_trades_that_ended_right": {str(q): round(float(np.quantile(mae[res > 0], q)), 0) for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
                  "share_beyond": {str(int(x)): round(float((mae >= x).mean()), 4) for x in (50, 100, 150, 200, 300, 500, LIQUIDATION_BPS)},
                  "ended_right_after_going_against_by": {str(int(x)): round(float((res[mae >= x] > 0).mean()), 4) if (mae >= x).sum() >= 10 else None
                                                         for x in (50, 100, 150, 200, 300)}},
              "stops": [], "turn": [], "account": {}}
        for stop in STOPS:
            for pause, label in ((0, "re-enter at once"), (-1, "pause for the holding time")):
                if stop == 0 and pause != 0:
                    continue
                best = {}
                for k_pause in ([0] if pause == 0 else [60, 120, 240]):
                    a2, s2, r2, m2, o2, h2 = fade(o, h, l, c, z, move, holds, zmin, stop, k_pause, 0.0)
                    d2 = ts[a2] < TEST_FROM
                    best[k_pause] = dict(stop_bps=stop, after_a_stop=label if pause == 0 else "pause %d minutes" % k_pause,
                                         stopped=round(float(h2.mean()), 4), design=stats(r2[d2], span["design"]),
                                         test=stats(r2[~d2], span["test"]))
                lv["stops"].extend(best.values())
        for turn in TURNS:
            for stop in (0.0, 100.0):
                a2, s2, r2, m2, o2, h2 = fade(o, h, l, c, z, move, holds, zmin, stop, 0, turn)
                d2 = ts[a2] < TEST_FROM
                lv["turn"].append(dict(wait_for_retrace_of=turn, stop_bps=stop, design=stats(r2[d2], span["design"]), test=stats(r2[~d2], span["test"]),
                                       test_buy=stats(r2[~d2 & (s2 > 0)]), test_sell=stats(r2[~d2 & (s2 < 0)])))
        for stop in (0.0, 100.0, 200.0):
            a2, s2, r2, m2, o2, h2 = fade(o, h, l, c, z, move, holds, zmin, stop, 0, 0.0)
            d2 = ts[a2] < TEST_FROM
            lv["account"]["stop %d" % stop if stop else "no stop"] = {
                "test_years": [account(r2[~d2], s) for s in SIZES], "all_years": [account(r2, s) for s in SIZES],
                "test_years_buy_only": [account(r2[~d2 & (s2 > 0)], s) for s in SIZES]}
        report["levels"]["%g" % zmin] = lv
    # the same trade taken only with the larger trend: buy a fall when the last 30 days rose, sell a rise when they fell
    big = np.zeros(n)
    big[TREND:] = c[TREND:] - c[:-TREND]
    ok_buy, ok_sell = big > 0, big < 0
    report["with_the_larger_trend"] = {"larger_trend": "sign of the return of the last 30 days", "levels": {}}
    for zmin in ZS:
        lv = {"stops": [], "account": {}}
        for stop in STOPS:
            at, side, res, mae, out, hit = fade(o, h, l, c, z, move, holds, zmin, stop, 0, 0.0, ok_buy, ok_sell)
            d = ts[at] < TEST_FROM
            lv["stops"].append(dict(stop_bps=stop, stopped=round(float(hit.mean()), 4), design=stats(res[d], span["design"]), test=stats(res[~d], span["test"]),
                                    all=stats(res, span["design"] + span["test"])))
            if stop in (0.0, 200.0, 300.0, 500.0):
                lv["account"]["stop %d" % stop if stop else "no stop"] = {"all_years": [account(res, sz) for sz in SIZES],
                                                                          "test_years": [account(res[~d], sz) for sz in SIZES]}
            if stop == 0.0:
                lv["worst_point_quantiles_bps"] = {str(q): round(float(np.quantile(mae, q)), 0) for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)}
                lv["by_year"] = {int(y): stats(res[year[at] == y]) for y in np.unique(year[at])}
        report["with_the_larger_trend"]["levels"]["%g" % zmin] = lv
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    if args.brief:
        for zk, lv in report["with_the_larger_trend"]["levels"].items():
            print("\nwith the larger trend, moves of at least %s sd; worst point against the trade %s" % (zk, lv["worst_point_quantiles_bps"]))
            for st in lv["stops"]:
                a_, d_, t_ = st["all"], st["design"], st["test"]
                if "net_bps" in a_:
                    print("   stop %4.0f: stopped %4.1f%% | all n %4d right %4.1f%% net %+6.1f (t %+4.1f) worst %+6.0f dd %5.0f | design %+6.1f | test %+6.1f (n %d)" % (
                        st["stop_bps"], 100 * st["stopped"], a_["n"], 100 * a_["right"], a_["net_bps"], a_["t_net"], a_["worst_bps"], a_["max_drawdown_bps"],
                        d_.get("net_bps", float("nan")), t_.get("net_bps", float("nan")), t_.get("n", 0)))
            for name, acc in lv["account"].items():
                print("   account, %s, all years: " % name + "; ".join("x%g: %.2fx dd %.0f%% worst %.0f%%" % (
                    a_["position_over_account"], a_["final_multiple"], 100 * a_["max_drawdown"], 100 * a_["worst_trade"]) for a_ in acc["all_years"]))
        return

    for zk, lv in report["levels"].items():
        p = lv["plain"]
        print("\n=== moves of at least %s sd (median move %.0f bps) ===" % (zk, lv["move_bps_median"]))
        for name in ("design", "test"):
            s = p[name]
            print("  %-6s n %4d (%.0f a year) right %.1f%% net %+6.1f (t %+.1f) median %+.0f worst %+.0f  lose>1%%: %.1f%%  lose>3%%: %.1f%%  drawdown %.0f" % (
                name, s["n"], s.get("per_year", 0), 100 * s["right"], s["net_bps"], s["t_net"], s["median_bps"], s["worst_bps"],
                100 * s["lose_over_1pct"], 100 * s["lose_over_3pct"], s["max_drawdown_bps"]))
        print("  by year (all | buy after a fall | sell after a rise): " + "; ".join(
            "%d: %s" % (y, " | ".join("%+.0f (n %d)" % (v[k]["net_bps"], v[k]["n"]) if "net_bps" in v[k] else "n %d" % v[k]["n"]
                                      for k in ("all", "buy_after_a_fall", "sell_after_a_rise"))) for y, v in lv["by_year"].items()))
        w = lv["worst_point_against_the_trade_bps"]
        print("  worst point against the trade: quantiles %s | winners %s" % (w["quantiles"], w["of_trades_that_ended_right"]))
        print("  share of trades that went against by at least: %s | of those, ended right: %s" % (w["share_beyond"], w["ended_right_after_going_against_by"]))
        print("  stops:")
        for s in lv["stops"]:
            d, t = s["design"], s["test"]
            if "net_bps" in d and "net_bps" in t:
                print("     stop %4.0f %-26s stopped %5.1f%% | design n %4d right %5.1f%% net %+6.1f (t %+.1f) dd %5.0f | test n %4d right %5.1f%% net %+6.1f (t %+.1f) worst %+5.0f dd %5.0f" % (
                    s["stop_bps"], s["after_a_stop"], 100 * s["stopped"], d["n"], 100 * d["right"], d["net_bps"], d["t_net"], d["max_drawdown_bps"],
                    t["n"], 100 * t["right"], t["net_bps"], t["t_net"], t["worst_bps"], t["max_drawdown_bps"]))
        print("  waiting for a turn:")
        for s in lv["turn"]:
            d, t = s["design"], s["test"]
            if "net_bps" in d and "net_bps" in t:
                print("     retrace %.2f stop %3.0f | design n %4d right %5.1f%% net %+6.1f (t %+.1f) | test n %4d right %5.1f%% net %+6.1f (t %+.1f) worst %+5.0f | buy %+6.1f sell %+6.1f" % (
                    s["wait_for_retrace_of"], s["stop_bps"], d["n"], 100 * d["right"], d["net_bps"], d["t_net"], t["n"], 100 * t["right"], t["net_bps"],
                    t["t_net"], t["worst_bps"], s["test_buy"].get("net_bps", float("nan")), s["test_sell"].get("net_bps", float("nan"))))
        for name, acc in lv["account"].items():
            print("  account, %s, test years: " % name + "; ".join("x%g: %.2fx dd %.0f%% worst %.0f%%" % (
                a["position_over_account"], a["final_multiple"], 100 * a["max_drawdown"], 100 * a["worst_trade"]) for a in acc["test_years"]))


if __name__ == "__main__":
    main()
