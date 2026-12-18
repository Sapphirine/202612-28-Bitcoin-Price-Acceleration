"""Does order flow help to pick the extreme moves that come back?

Input: the table of ``analysis.reversal_flow`` (reversal candidates with second-level features, 2022 onwards).
For three groups of candidates and four sets of inputs, gradient-boosted trees are trained on all earlier years
and scored on 2024, 2025 and 2026. The scored candidates are traded one position at a time (fade, hold half
the move, taker fee): all of them, and the half the model ranks higher within that year.

    python -m analysis.reversal_flow_model --table results/local/5y/reversal_candidates.parquet --out results/reversal_flow.json
"""
import argparse
import json
import math

import lightgbm as lgb
import numpy as np
import pandas as pd

FEE_BPS = 10.0
YEARS = (2024, 2025, 2026)
PARAMS = dict(objective="huber", alpha=150.0, learning_rate=0.03, num_leaves=8, min_data_in_leaf=120, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0, num_threads=2, verbose=-1, seed=3)
FLOW = ("flow_", "big_", "ord_", "max_buy", "max_sell", "sweep_")


def one_at_a_time(t, hold_min):
    keep, free = [], -1
    for i in np.argsort(t, kind="stable"):
        if t[i] >= free:
            keep.append(i)
            free = t[i] + (hold_min[i] + 1) * 60_000
    return np.asarray(keep, dtype=np.int64)


def stats(r, years):
    n = len(r)
    if n < 8:
        return dict(n=int(n))
    net = r - FEE_BPS
    se = r.std(ddof=1) / math.sqrt(n)
    eq = np.concatenate([[0.0], np.cumsum(net)])
    return dict(n=int(n), per_year=round(n / years, 1), right=round(float((r > 0).mean()), 4), gross_bps=round(float(r.mean()), 2),
                net_bps=round(float(net.mean()), 2), t_net=round(float(net.mean() / se), 2), worst_bps=round(float(r.min()), 0),
                max_drawdown_bps=round(float((np.maximum.accumulate(eq) - eq).max()), 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = pd.read_parquet(args.table)
    d["year"] = pd.to_datetime(d["ts_key"], unit="ms").dt.year
    d["size"] = d["z"].abs()
    d["buy"] = (d["side"] > 0).astype(float)
    second = [c for c in d.columns if c.startswith("s_")]
    flow = [c for c in second if c[2:].startswith(FLOW)]
    rest = [c for c in second if c not in flow]
    base = ["size", "k", "level", "buy"]
    sets = {"size of the move only": base, "plus price and volume": base + rest, "plus order flow": base + second, "order flow only": base + flow}
    scopes = {"moves of 2 to 8 hours, 5 sd": (d["k"] >= 120) & (d["level"] >= 5),
              "moves of 2 to 8 hours, 4 sd and more": (d["k"] >= 120) & (d["level"] >= 4),
              "every candidate (30 minutes to 8 hours, 3 sd and more)": d["k"] > 0}
    last = pd.to_datetime(d["ts_key"].max(), unit="ms")
    years = (last - pd.Timestamp("%d-01-01" % YEARS[0])).days / 365.25
    report = {"fee_bps": FEE_BPS, "candidates": int(len(d)), "first": str(pd.to_datetime(d["ts_key"].min(), unit="ms")), "last": str(last),
              "scored_years": list(YEARS), "features": {"order_flow": len(flow), "price_and_volume": len(rest)}, "scopes": {}}
    for scope, mask in scopes.items():
        sub = d[mask].reset_index(drop=True)
        row = {"candidates": int(len(sub)), "inputs": {}}
        for name, cols in sets.items():
            every, top, corr = [], [], {}
            for year in YEARS:
                start = pd.Timestamp("%d-01-01" % year).value // 10 ** 6
                tr = sub[sub["ts_key"] < start - 86_400_000]
                te = sub[sub["year"] == year]
                if len(tr) < 300 or len(te) < 40:
                    continue
                model = lgb.train(PARAMS, lgb.Dataset(tr[cols], np.clip(tr["result"], -400.0, 400.0)), 200)
                pred = model.predict(te[cols])
                res, t, hold = te["result"].to_numpy(), te["ts_key"].to_numpy(), (te["k"] // 2).to_numpy()
                corr[year] = round(float(pd.Series(pred).corr(pd.Series(res), method="spearman")), 3)
                every.append(res[one_at_a_time(t, hold)])
                pick = np.flatnonzero(pred >= np.quantile(pred, 0.5))
                top.append(res[pick[one_at_a_time(t[pick], hold[pick])]])
            if every:
                row["inputs"][name] = {"rank_correlation": corr, "all": stats(np.concatenate(every), years),
                                       "upper_half": stats(np.concatenate(top), years)}
        report["scopes"][scope] = row
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    for scope, row in report["scopes"].items():
        print("\n%s: %d candidates" % (scope, row["candidates"]))
        for name, r in row["inputs"].items():
            a, u = r["all"], r["upper_half"]
            print("   %-24s rank correlation %s | all: n %4d right %.1f%% %+6.1f after fees (t %+.1f) | upper half: n %4d right %.1f%% %+6.1f (t %+.1f)" % (
                name, list(r["rank_correlation"].values()), a["n"], 100 * a["right"], a["net_bps"], a["t_net"], u["n"], 100 * u["right"], u["net_bps"], u["t_net"]))


if __name__ == "__main__":
    main()
