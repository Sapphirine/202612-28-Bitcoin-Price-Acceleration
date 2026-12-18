"""The two main lines together, at the level of an account.

Line 1: the fade of a 5-sd move of 2 to 8 hours, taken only with the 30-day trend (no stop, held 1 to 4 hours).
Line 2: the model's most confident 5 percent of 4-hour bars (stop 2 units, leave when the move weakens).

Trades come from ``analysis.reversal_assets --trades`` and from the trades file of ``analysis.playbook_model``.
Each trade is sized from the account at its entry: line 2 by risk (a stop costs a fixed share of the account),
line 1 by a fixed share of the account (it has no stop). The sum of open positions is capped; a trade that would
exceed the cap is skipped. Results are compounded and reported per year, with the deepest drawdown.

Not included: funding payments, slippage beyond the next open, and the fact that fills on eleven instruments at
once need attention that one person may not have.

    python -m analysis.portfolio --reversal reversal_trades.parquet --trend playbook_trades_all.parquet \
        --model results/playbook_all.json --out results/portfolio.json
"""
import argparse
import json

import numpy as np
import pandas as pd

FEE_BPS = 10.0
START = pd.Timestamp("2023-01-01").value // 10 ** 6
YEAR_MS = 365.25 * 86.4e6


def simulate(trades, risk, weight, cap):
    """trades: entry, exit, res (bps before the fee), risk_bps (stop distance; NaN = no stop). Returns the account path."""
    t = trades.sort_values("entry").reset_index(drop=True)
    entry, exit_, res, rb = (t[k].to_numpy() for k in ("entry", "exit", "res", "risk_bps"))
    equity, open_ = 1.0, []                       # open_: (exit time, notional, result)
    times, path, taken, skipped, worst, expo = [START], [1.0], 0, 0, 0.0, []
    for i in range(len(t)):
        open_.sort()
        while open_ and open_[0][0] <= entry[i]:
            x, notional, r = open_.pop(0)
            pnl = notional * (r - FEE_BPS) / 1e4
            worst = min(worst, pnl / equity)
            equity += pnl
            times.append(x)
            path.append(equity)
        gross = sum(n for _, n, _ in open_)
        notional = weight * equity if np.isnan(rb[i]) else min(risk * equity / (rb[i] / 1e4), equity)
        if gross + notional > cap * equity:
            skipped += 1
            continue
        open_.append((exit_[i], notional, res[i]))
        expo.append((gross + notional) / equity)
        taken += 1
    for x, notional, r in sorted(open_):
        pnl = notional * (r - FEE_BPS) / 1e4
        worst = min(worst, pnl / equity)
        equity += pnl
        times.append(x)
        path.append(equity)
    times, path = np.asarray(times), np.asarray(path)
    years = max((times[-1] - START) / YEAR_MS, 1e-9)
    dd = 1.0 - path / np.maximum.accumulate(path)
    by_year = {}
    for y in sorted(set(pd.to_datetime(times, unit="ms").year)):
        m = pd.to_datetime(times, unit="ms").year <= y
        m0 = pd.to_datetime(times, unit="ms").year < y
        a = path[m0][-1] if m0.any() else 1.0
        by_year[int(y)] = round(float(path[m][-1] / a - 1.0), 4)
    return dict(trades=taken, skipped_for_the_cap=skipped, per_year=round(taken / years, 1), final_multiple=round(float(path[-1]), 3),
                yearly_growth=round(float(path[-1] ** (1 / years) - 1), 4), max_drawdown=round(float(dd.max()), 4),
                worst_trade_share_of_account=round(float(worst), 4), average_open_position_over_account=round(float(np.mean(expo)) if expo else 0.0, 3),
                by_year=by_year)


MAJORS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LTC", "BCH", "LINK", "AVAX", "DOT")


def wide(path, out):
    """The four-hour signals of ``analysis.playbook_wide`` (every instrument scored by models that never saw it) as an account:
    by confidence tier, on all instruments and on the eleven majors, for several sizes of risk per trade."""
    t = pd.read_parquet(path)
    t = t[(t["line"] == "trend") & (t["end"] >= START)]
    report = {"fee_bps": FEE_BPS, "from": "2023-01-01", "sizing": "a stop (2 units) costs `risk` of the account; open positions together at most `cap` x account",
              "scenarios": []}
    for top in sorted(t["top"].unique(), reverse=True):
        d = t[t["top"] == top]
        tr = pd.DataFrame({"inst": d["name"].to_numpy(), "entry": d["end"].to_numpy(), "exit": d["end"].to_numpy() + d["held"].to_numpy() * 240 * 60_000,
                           "res": d["res"].to_numpy(), "risk_bps": 2.0 * d["u"].to_numpy()})
        for scope, mask in (("all instruments", tr["inst"] != ""), ("eleven majors", tr["inst"].isin(MAJORS)), ("BTC only", tr["inst"] == "BTC")):
            for risk, cap in ((0.0025, 2.0), (0.005, 3.0), (0.01, 5.0)):
                s = simulate(tr[mask], risk, 0.0, cap)
                report["scenarios"].append(dict(top=float(top), instruments=scope, n_instruments=int(tr[mask]["inst"].nunique()), risk=risk, cap=cap, **s))
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    for s in report["scenarios"]:
        print("top %3.0f%% %-16s (%2d) risk %.2f%% cap %g | trades %5d (skipped %4d) | x%.2f, %+6.1f%% a year, drawdown %4.1f%%, worst trade %+5.1f%% | %s" % (
            100 * s["top"], s["instruments"], s["n_instruments"], 100 * s["risk"], s["cap"], s["trades"], s["skipped_for_the_cap"], s["final_multiple"],
            100 * s["yearly_growth"], 100 * s["max_drawdown"], 100 * s["worst_trade_share_of_account"],
            " ".join("%d:%+.0f%%" % (y, 100 * v) for y, v in s["by_year"].items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reversal", default=None)
    ap.add_argument("--trend", default=None)
    ap.add_argument("--model", default=None, help="report of the model run, for the instrument names")
    ap.add_argument("--wide", default=None, help="trades of analysis.playbook_wide: only the account by confidence tier is computed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.wide:
        return wide(args.wide, args.out)
    names = json.load(open(args.model))["instruments"]
    r = pd.read_parquet(args.reversal)
    r = r[r["with_trend"] & (r["ts"] >= START)]
    line1 = pd.DataFrame({"inst": r["inst"].to_numpy(), "entry": r["ts"].to_numpy(), "exit": r["exit_ts"].to_numpy(), "res": r["res"].to_numpy(),
                          "risk_bps": np.nan, "line": 1})
    t = pd.read_parquet(args.trend)
    t = t[(t["scale"] == 240) & (t["end"] >= START)]
    line2 = pd.DataFrame({"inst": [names[i] for i in t["inst"].to_numpy()], "entry": t["end"].to_numpy(),
                          "exit": t["end"].to_numpy() + t["held"].to_numpy() * 240 * 60_000, "res": t["res"].to_numpy(),
                          "risk_bps": 2.0 * t["u"].to_numpy(), "line": 2})
    both = pd.concat([line1, line2], ignore_index=True)
    report = {"fee_bps": FEE_BPS, "from": "2023-01-01", "sizing": {"line 2": "a stop costs `risk` of the account", "line 1": "position = `weight` x account",
                                                                  "cap": "open positions together at most `cap` x account"},
              "trades_available": {"line 1": int(len(line1)), "line 2": int(len(line2))}, "scenarios": []}
    sizes = {"BTC only": ((0.005, 0.25, 10.0), (0.01, 0.5, 10.0), (0.02, 1.0, 10.0)),
             "all instruments": ((0.0025, 0.1, 2.0), (0.005, 0.25, 4.0), (0.01, 0.5, 4.0), (0.02, 1.0, 8.0))}
    for scope, mask in (("BTC only", both["inst"] == "BTC"), ("all instruments", both["inst"] != "")):
        for label, lm in (("both lines", both["line"] > 0), ("line 1 only", both["line"] == 1), ("line 2 only", both["line"] == 2)):
            for risk, weight, cap in sizes[scope]:
                s = simulate(both[mask & lm], risk, weight, cap)
                report["scenarios"].append(dict(instruments=scope, lines=label, risk=risk, weight=weight, cap=cap, **s))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("trades since 2023: line 1 %d, line 2 %d" % (len(line1), len(line2)))
    for s in report["scenarios"]:
        print("%-16s %-12s risk %.1f%% weight %.2f cap %g | trades %4d (skipped %4d) | x%.2f, %+5.1f%% a year, drawdown %4.1f%%, worst trade %+5.1f%% | %s" % (
            s["instruments"], s["lines"], 100 * s["risk"], s["weight"], s["cap"], s["trades"], s["skipped_for_the_cap"], s["final_multiple"],
            100 * s["yearly_growth"], 100 * s["max_drawdown"], 100 * s["worst_trade_share_of_account"],
            " ".join("%d:%+.0f%%" % (y, 100 * v) for y, v in s["by_year"].items())))


if __name__ == "__main__":
    main()
