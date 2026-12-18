"""Is the direction of the next minutes predictable from candles at all?

Three checks that do not depend on the exit rule:

impulse     after a bar of a given size (body in ATR), how far does price continue from the next open?
            Every bar of the history is used.
horizons    mean continuation of every trend candidate over fixed horizons, in the direction of its run.
model       gradient-boosted trees asked to predict whether a candidate continues over 15 and 60 bars,
            trained before 2025 and scored on 2026: AUC and the realised move per decile of the forecast.

    python -m analysis.direction --raw 'data/raw/*.csv.gz' --events results/local --out results/direction.json
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis.build_local import read_raw
from analysis.lab import FEATURES, fit_gbm, load
from btcx.config import MINUTE_MS
from btcx.indicators import regularize


def impulse(base):
    c, o, h, l, v = (base[k].to_numpy() for k in ("close", "open", "high", "low", "vol_quote"))
    prev = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    body = (c - o) / atr
    n = len(c)
    df = pd.DataFrame({"size": np.abs(body)})
    for hh in (1, 5, 15, 60):
        f = np.full(n, np.nan)
        k = np.arange(n - hh - 1)
        f[k] = np.sign(body[k]) * (c[k + hh] / o[k + 1] - 1.0) * 1e4
        df["h%d" % hh] = f
    df = df[np.isfinite(df["size"]) & (df["size"] > 0) & (base["filled"].to_numpy() == 0)]
    bins = pd.cut(df["size"], [0, 0.5, 1, 2, 3, 5, 8, 1000], labels=["<0.5", "0.5-1", "1-2", "2-3", "3-5", "5-8", "8+"])
    rows = []
    for name, g in df.groupby(bins, observed=True):
        row = dict(body_atr=str(name), bars=int(len(g)))
        for hh in (1, 5, 15, 60):
            x = g["h%d" % hh].dropna()
            row["bps_%d" % hh] = round(float(x.mean()), 3)
            row["t_%d" % hh] = round(float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), 2)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = regularize(read_raw(args.raw))
    out = {"impulse": impulse(base)}
    for r in out["impulse"]:
        print("body %-6s bars %8d  +1: %+.2f  +5: %+.2f  +15: %+.2f  +60: %+.2f bps" % (
            r["body_atr"], r["bars"], r["bps_1"], r["bps_5"], r["bps_15"], r["bps_60"]), flush=True)

    c, o = base["close"].to_numpy(), base["open"].to_numpy()
    n, ts0 = len(c), int(base["ts"].iloc[0])
    del base
    ev = load(args.events + "/events_trend.parquet")
    ev = ev[FEATURES + ["ts", "dir", "etype", "split"]]            # nothing else is needed; keeps memory in check
    g = ((ev["ts"].to_numpy() - ts0) // MINUTE_MS).astype(np.int64)
    d = ev["dir"].to_numpy().astype(float)
    horizons = (5, 15, 30, 60)
    for hh in horizons:
        ok = g + 1 + hh < n
        r = np.full(len(ev), np.nan)
        r[ok] = d[ok] * (c[g[ok] + hh] / o[g[ok] + 1] - 1.0)
        ev["fwd%d" % hh] = r
    out["horizons"] = []
    for et, grp in ev.groupby("etype"):
        row = dict(etype=et, n=int(len(grp)))
        for hh in horizons:
            x = grp["fwd%d" % hh].dropna()
            row["bps_%d" % hh] = round(1e4 * float(x.mean()), 3)
            row["t_%d" % hh] = round(float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), 2)
        out["horizons"].append(row)
        print(row, flush=True)

    out["model"] = []
    for hh in (15, 60):
        sub = ev[ev["fwd%d" % hh].notna()][FEATURES + ["split", "fwd%d" % hh]].reset_index(drop=True)
        sub["label"] = (sub["fwd%d" % hh] > 0).astype("int8")
        model, p = fit_gbm(sub, "label", verbose=False)
        auc = {s: round(float(roc_auc_score(sub.loc[sub.split == s, "label"], p[sub.split == s])), 4)
               for s in ("train", "val", "test")}
        te = sub[sub.split == "test"]
        dec = te.groupby(pd.qcut(p[te.index], 10, labels=False, duplicates="drop"))["fwd%d" % hh].mean() * 1e4
        # the size of the move, with the volatility scale removed, as a regression
        y = (sub["fwd%d" % hh] * 1e4 / sub["f_natr_bps"].clip(lower=0.5)).clip(-15, 15)
        tr = sub.split == "train"
        reg = lgb.train(dict(objective="l2", learning_rate=0.02, num_leaves=31, min_data_in_leaf=2000, feature_fraction=0.5,
                             bagging_fraction=0.5, bagging_freq=1, lambda_l2=50.0, num_threads=2, verbose=-1, seed=3),
                        lgb.Dataset(sub.loc[tr, FEATURES], y[tr]), 300)
        mu = reg.predict(sub[FEATURES])
        k = (sub.split == "test").to_numpy()
        ic = float(np.corrcoef(pd.Series(mu[k]).rank(), y[k].rank())[0, 1])
        dec_reg = sub[k].groupby(pd.qcut(mu[k], 10, labels=False, duplicates="drop"))["fwd%d" % hh].mean() * 1e4
        row = dict(horizon_bars=hh, auc=auc, trees=int(model.best_iteration),
                   test_bps_by_decile_of_probability=[round(float(x), 3) for x in dec],
                   rank_ic_test=round(ic, 4), test_bps_by_decile_of_forecast=[round(float(x), 3) for x in dec_reg])
        out["model"].append(row)
        print(row, flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
