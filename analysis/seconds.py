"""Inside the minute: what happens in the seconds after a fast break is triggered.

The 1-minute history says how a trade ends, not what the first seconds look like. With the exchange's
1-second candles (a few months) this script follows every stop entry of the rule second by second:

path        mean move in the trade's direction 1 ... 600 seconds after the trigger, measured from the stop
            level (a resting order), from the next second (an algorithm reacting at once) and from three
            and five seconds later (a person).
bursts      the same question without the rule: after price moves k ATR within w seconds, does it go on?
model       gradient-boosted trees on what is known at the trigger second, asked which entries are still
            ahead after 60 seconds; trained on the first 70% of the days, scored on the rest.

    python -m analysis.seconds --raw 'data/raw_1s/*.csv.gz' --out results/seconds.json
"""
import argparse
import glob
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from btcx.config import PRESETS, RAW_COLUMNS
from btcx.features import FEATURES, build_events

HORIZONS = [1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600]
FEE_BPS = 10.0


def load_seconds(pattern):
    files = sorted(glob.glob(pattern))
    sec = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)[RAW_COLUMNS]
    sec = sec.drop_duplicates("ts").sort_values("ts")
    grid = np.arange(sec["ts"].iloc[0], sec["ts"].iloc[-1] + 1000, 1000, dtype="int64")
    missing = len(grid) - len(sec)
    sec = sec.set_index("ts").reindex(grid)
    sec["close"] = sec["close"].ffill()
    for col in ("open", "high", "low"):
        sec[col] = sec[col].fillna(sec["close"])
    sec[["vol", "vol_ccy", "vol_quote"]] = sec[["vol", "vol_ccy", "vol_quote"]].fillna(0.0)
    return sec.reset_index().rename(columns={"index": "ts"}), len(files), int(missing)


def to_minutes(sec):
    g = sec.groupby(sec["ts"].to_numpy() // 60_000, sort=True)
    out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                vol=("vol", "sum"), vol_ccy=("vol_ccy", "sum"), vol_quote=("vol_quote", "sum"), n=("ts", "size"))
    out.insert(0, "ts", out.index.to_numpy().astype("int64") * 60_000)
    return out[out["n"] == 60].drop(columns="n").reset_index(drop=True)


def mean_se(x):
    x = x[np.isfinite(x)]
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))), int(len(x))


def trigger_paths(sec, ev):
    """For every stop entry: the second its level was first touched and the signed path after it, in bps."""
    t0 = int(sec["ts"].iloc[0])
    o, h, l, c = (sec[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(c)
    k0 = ((ev["ts"].to_numpy() + 60_000 - t0) // 1000).astype(np.int64)            # first second of the fill minute
    keep = (k0 >= 600) & (k0 + 60 + max(HORIZONS) + 6 < n)
    ev, k0 = ev[keep].reset_index(drop=True), k0[keep]
    s = ev["dir"].to_numpy().astype(float)
    level = ev["level"].to_numpy()
    win = k0[:, None] + np.arange(60)[None, :]
    touched = np.where(s[:, None] > 0, h[win] >= level[:, None], l[win] <= level[:, None])
    ok = touched.any(axis=1)
    ev, k0, s, level, touched = ev[ok].reset_index(drop=True), k0[ok], s[ok], level[ok], touched[ok]
    sec_in_min = touched.argmax(axis=1)
    tau = k0 + sec_in_min
    entries = {"stop order filled at its level": level, "market order one second after the trigger": o[tau + 1],
               "three seconds after the trigger": o[tau + 3], "five seconds after the trigger": o[tau + 5]}
    paths = {name: {hh: 1e4 * s * (c[tau + hh] / px - 1.0) for hh in HORIZONS} for name, px in entries.items()}
    slip = {name: 1e4 * s * (px / level - 1.0) for name, px in entries.items()}
    return ev, tau, sec_in_min, paths, slip


def bursts(sec, minute_atr_at_second):
    """Unconditional bursts: |move over w seconds| >= k ATR, first second of each burst only."""
    o, c = sec["open"].to_numpy(), sec["close"].to_numpy()
    n = len(c)
    rows = []
    for w in (3, 5, 10):
        move = np.full(n, np.nan)
        move[w:] = (c[w:] - c[:-w]) / minute_atr_at_second[w:]
        for k in (0.5, 1.0, 2.0, 3.0, 4.0):
            hit = np.abs(move) >= k
            first = hit & ~np.concatenate([[False] * w, pd.Series(hit).rolling(w).max().shift(1).fillna(0).to_numpy()[w:].astype(bool)])
            idx = np.flatnonzero(first)
            idx = idx[(idx > 3600) & (idx + 601 < n)]
            sgn = np.sign(move[idx])
            if len(idx) < 30:
                continue
            row = dict(window_s=w, size_atr=k, bursts=int(len(idx)))
            for hh in (5, 10, 30, 60, 300, 600):
                m, se, _ = mean_se(1e4 * sgn * (c[idx + hh] / o[idx + 1] - 1.0))
                row["bps_%d" % hh] = round(m, 3)
                row["t_%d" % hh] = round(m / se, 2) if se > 0 else None
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sec, n_files, missing = load_seconds(args.raw)
    minutes = to_minutes(sec)
    days = (sec["ts"].iloc[-1] - sec["ts"].iloc[0]) / 86.4e6
    out = {"data": dict(days=round(days, 1), seconds=int(len(sec)), missing_seconds=missing,
                        first=str(pd.to_datetime(sec["ts"].iloc[0], unit="ms")), last=str(pd.to_datetime(sec["ts"].iloc[-1], unit="ms")),
                        seconds_with_trades=round(float((sec["vol_quote"] > 0).mean()), 4))}
    print(out["data"], flush=True)

    ev, df = build_events(minutes, PRESETS["stop"])
    ev = ev[ev["closed"] == 1].reset_index(drop=True)
    ev, tau, sec_in_min, paths, slip = trigger_paths(sec, ev)
    out["events"] = dict(n=int(len(ev)), per_day=round(len(ev) / days, 1), rule_gross_bps=round(1e4 * float(ev["gross_ret"].mean()), 3),
                         median_trigger_second=float(np.median(sec_in_min)),
                         atr_bps=round(float(ev["f_natr_bps"].median()), 2))
    out["path"] = {}
    for name in paths:
        m, se, _ = mean_se(slip[name])
        rows = []
        for hh in HORIZONS:
            mu, s_e, _ = mean_se(paths[name][hh])
            rows.append(dict(seconds=hh, bps=round(mu, 3), se=round(s_e, 3)))
        out["path"][name] = dict(entry_vs_level_bps=round(m, 3), by_horizon=rows)
        print("%-44s cost vs level %+.2f bps | " % (name, m) + "  ".join("%ds %+.2f" % (r["seconds"], r["bps"]) for r in rows if r["seconds"] in (5, 30, 60, 300, 600)), flush=True)
    for et in ("A", "B"):
        k = (ev["etype"] == et).to_numpy()
        out["path"]["type %s, market order one second after the trigger" % et] = dict(
            n=int(k.sum()), by_horizon=[dict(seconds=hh, bps=round(float(np.nanmean(paths["market order one second after the trigger"][hh][k])), 3)) for hh in HORIZONS])

    # ATR of the last finished minute, mapped to every second
    t0 = int(sec["ts"].iloc[0])
    atr_min = df["atr"].shift(1).to_numpy()
    m_idx = ((sec["ts"].to_numpy() - int(df["ts"].iloc[0])) // 60_000).clip(0, len(df) - 1)
    atr_sec = np.where(atr_min[m_idx] > 0, atr_min[m_idx], np.nan)
    out["bursts"] = bursts(sec, atr_sec)
    for r in out["bursts"]:
        print("burst %2ds >= %.1f ATR: n=%7d  +5s %+.2f  +30s %+.2f  +60s %+.2f  +300s %+.2f bps (t60 %s)" % (
            r["window_s"], r["size_atr"], r["bursts"], r["bps_5"], r["bps_30"], r["bps_60"], r["bps_300"], r["t_60"]), flush=True)

    # can a model tell at the trigger second which entries are still ahead a minute later?
    o, c, vq = sec["open"].to_numpy(), sec["close"].to_numpy(), sec["vol_quote"].to_numpy()
    s = ev["dir"].to_numpy().astype(float)
    a = ev["atr_at_signal"].to_numpy()
    X = ev[FEATURES].fillna(0.0).astype("float32").copy()
    X["x_second"] = sec_in_min
    X["x_overshoot"] = s * (c[tau] - ev["level"].to_numpy()) / a
    for w in (1, 3, 5, 10, 30):
        X["x_ret%d" % w] = s * (c[tau] - c[tau - w]) / a
    csum = np.concatenate([[0.0], np.cumsum(vq)])
    X["x_vol5"] = (csum[tau + 1] - csum[tau - 4]) / np.maximum(1e-9, (csum[tau - 4] - csum[tau - 604]) / 120.0)
    y_ret = 1e4 * s * (c[tau + 60] / o[tau + 1] - 1.0)
    cut = int(0.7 * len(ev))                                   # events are in time order
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.6,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=20.0, num_threads=2, verbose=-1, seed=5)
    model = lgb.train(params, lgb.Dataset(X.iloc[:cut], (y_ret[:cut] > 0).astype(int)), 200)
    p = model.predict(X.iloc[cut:])
    test_ret = y_ret[cut:]
    dec = pd.Series(test_ret).groupby(pd.qcut(p, 10, labels=False, duplicates="drop")).mean()
    out["model"] = dict(train=int(cut), test=int(len(ev) - cut), auc=round(float(roc_auc_score(test_ret > 0, p)), 4),
                        test_bps_60s_by_decile=[round(float(x), 3) for x in dec],
                        test_mean_bps_60s=round(float(test_ret.mean()), 3),
                        top_decile_beats_fee=round(float((test_ret[p >= np.quantile(p, 0.9)] > FEE_BPS).mean()), 4))
    print(out["model"], flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
