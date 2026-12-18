"""The four-hour signals on instruments the models never saw.

``analysis.playbook_model --save-walk`` keeps the model of every test year (trained on eleven instruments, on data
before that year) and its thresholds. Here those frozen models score the four-hour bars of other perpetual swaps,
year by year: nothing is fitted, no threshold is moved. The test is out of sample twice, in time and in
instruments. Bars come from the exchange's public candles; the features are the same function as in training
(taker flow left out, exchange candles do not carry it).

Instruments are the most traded USDT swaps today that are not in the training set and were listed early enough.
That choice looks back from today (an instrument that was delisted is not in it), which is stated in the report.

    python -m analysis.playbook_new --models final_folder --top 40 --out results/playbook_new.json
"""
import argparse
import json
import os
import time
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd

from analysis.playbook import CAP, FEE_BPS, WARMUP, one_side
from analysis.playbook_model import TOPS, stats, take
from btcx.setups import unit_of

SCALE = 240
BAR = SCALE * 60_000
NOT_CRYPTO = {"USDC", "FDUSD", "TUSD", "DAI", "USDE", "PAXG", "XAUT"}      # pegged to the dollar or to gold
FROM = 1_640_995_200_000          # 2022-01-01


def get(path, **params):
    url = "https://www.okx.com/api/v5/" + path + "?" + "&".join("%s=%s" % kv for kv in params.items())
    err = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "e6893-btc-project/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read())
            if body.get("code") == "0":
                return body["data"]
            err = body.get("msg")
        except Exception as exc:
            err = repr(exc)
        time.sleep(0.4 * 2 ** attempt)
    raise RuntimeError("OKX request failed (%s): %s" % (url, err))


def universe(skip, top, listed_before):
    """USDT perpetual swaps by turnover of the last 24 hours, without the training instruments."""
    spec = {r["instId"]: r for r in get("public/instruments", instType="SWAP") if r.get("settleCcy") == "USDT" and r.get("state") == "live"}
    rows = []
    for t in get("market/tickers", instType="SWAP"):
        s = spec.get(t["instId"])
        if not s or not t.get("last") or not t.get("volCcy24h"):
            continue
        name = t["instId"].split("-")[0]
        if name in skip or name in NOT_CRYPTO or int(s.get("listTime") or 0) > listed_before:
            continue
        rows.append((float(t["volCcy24h"]) * float(t["last"]), name, int(s["listTime"])))
    rows.sort(reverse=True)
    return [(name, usd, listed) for usd, name, listed in rows[:top]]


def candles(name, since=FROM, pause=0.11):
    rows, cursor = {}, None
    while True:
        params = dict(instId=name + "-USDT-SWAP", bar="4H", limit=300)
        if cursor is not None:
            params["after"] = cursor
        data = get("market/history-candles", **params)
        if not data:
            break
        for r in data:
            if r[8] == "1":
                rows[int(r[0])] = [float(x) for x in r[1:6]]
        cursor = min(int(r[0]) for r in data)
        if cursor <= since:
            break
        time.sleep(pause)
    ts = np.asarray(sorted(k for k in rows if k >= since), dtype=np.int64)
    return ts, np.asarray([rows[k] for k in ts], dtype=np.float64).reshape(len(ts), 5)


def bars_from(ts, x):
    """Bars on a regular grid (a missing bar is flat at the last close with no volume), as the training data fills gaps."""
    grid = np.arange(ts[0], ts[-1] + BAR, BAR, dtype=np.int64)
    df = pd.DataFrame(x, index=ts, columns=["open", "high", "low", "close", "vol"]).reindex(grid)
    missing = int(df["close"].isna().sum())
    df["close"] = df["close"].ffill()
    for col in ("open", "high", "low"):
        df[col] = df[col].fillna(df["close"])
    df["vol"] = df["vol"].fillna(0.0)
    o, h, l, c = (1e4 * np.log(df[k].to_numpy()) for k in ("open", "high", "low", "close"))
    return dict(ts=grid, o=o, h=h, l=l, c=c, v=df["vol"].to_numpy(), u=unit_of(c), scale=SCALE, buy=None, sell=None), missing


def frame(B, names=None):
    """Rows of one instrument (both sides) in the layout of ``analysis.playbook_model.load``, with the feature matrix.
    names: the feature order of a fitted model; None takes every feature (the order is returned as a third value)."""
    end = B["ts"] + BAR
    parts, X, given = [], [], names is not None
    for s, side in enumerate(("long", "short")):
        F, y = one_side(B, side)
        if names is None:
            names = list(F.keys())
        keep = np.flatnonzero((np.arange(len(end)) >= WARMUP) & np.isfinite(y["res_base"]) & np.isfinite(y["res_bar"]))
        X.append(np.column_stack([F[k][keep] for k in names]).astype(np.float32))
        parts.append(pd.DataFrame({"side": s, "bar": keep, "end": end[keep], "u": B["u"][keep], "res": y["res_base"][keep], "held": y["held_base"][keep],
                                   "barrier": y["bar"][keep], "res_bar": y["res_bar"][keep], "held_bar": y["held_bar"][keep]}))
    D, X = pd.concat(parts, ignore_index=True), np.concatenate(X)
    return (D, X) if given else (D, X, names)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="folder written by analysis.playbook_model --save-walk")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=40, help="how many instruments, by turnover today")
    ap.add_argument("--inst", default=None, help="instead of the turnover ranking: these instruments")
    ap.add_argument("--cache", default=None, help="folder with (or for) the bars: NAME.npz with ts and x")
    ap.add_argument("--listed-before", default="2023-07-01")
    ap.add_argument("--trades", default=None)
    args = ap.parse_args(argv)
    walk = json.load(open(os.path.join(args.models, "walk.json")))
    names, seeds, years = walk["features"], walk["seeds"], sorted(int(y) for y in walk["years"])
    boosters = {(y, t): [lgb.Booster(model_file=os.path.join(args.models, "%d_%s_seed%d.txt" % (y, t, s))) for s in seeds]
                for y in years for t in ("reg", "cls")}
    if args.inst:
        chosen = [(k, None, None) for k in args.inst.split(",")]
    else:
        chosen = universe(set(walk["instruments"]), args.top, pd.Timestamp(args.listed_before).value // 10 ** 6)
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    frames, info, t0 = [], {}, time.time()
    for a, (name, usd, listed) in enumerate(chosen):
        path = os.path.join(args.cache, name + ".npz") if args.cache else None
        if path and os.path.exists(path):
            z = np.load(path)
            ts, x = z["ts"], z["x"]
        else:
            ts, x = candles(name)
            if path:
                np.savez_compressed(path, ts=ts, x=x)
        if len(ts) < 1_300:
            info[name] = dict(bars=int(len(ts)), skipped="too short")
            continue
        B, missing = bars_from(ts, x)
        D, X = frame(B, names)
        D["inst"], D["scale"] = a, SCALE
        D["year"] = pd.to_datetime(D["end"], unit="ms").dt.year
        D["score_reg"], D["score_cls"] = np.nan, np.nan
        for y in years:
            m = (D["year"] == y).to_numpy()
            if m.any():
                for t in ("reg", "cls"):
                    D.loc[m, "score_" + t] = np.mean([b.predict(X[m]) for b in boosters[(y, t)]], axis=0)
        frames.append(D[np.isfinite(D["score_reg"])])
        info[name] = dict(bars=int(len(ts)), missing_bars=missing, first=str(pd.to_datetime(ts[0], unit="ms"))[:10],
                          turnover_24h_usd=None if usd is None else round(usd), unit_bps=round(float(np.median(B["u"][WARMUP:])), 1))
        print("%-8s %5d bars from %s, unit %.0f bps (%.0f s)" % (name, len(ts), info[name]["first"], info[name]["unit_bps"], time.time() - t0), flush=True)
    D = pd.concat(frames, ignore_index=True)
    insts = [k for k, _, _ in chosen]
    judged = sorted(D["inst"].unique())
    span = (D["end"].max() - D["end"].min()) / (365.25 * 86.4e6)
    report = {"fee_bps": FEE_BPS, "scale_minutes": SCALE, "trained_on": walk["instruments"], "instruments": {insts[a]: info[insts[a]] for a in judged},
              "skipped": {k: v for k, v in info.items() if "skipped" in v}, "test_years": years, "rows": int(len(D)),
              "every_bar": {side: dict(net_bps=round(float(D[D["side"] == s]["res"].mean() - FEE_BPS), 2), right=round(float((D[D["side"] == s]["res"] > 0).mean()), 4))
                            for s, side in ((0, "long"), (1, "short"))}, "trend": [], "target": []}
    best = []
    for line, target, res, held in (("trend", "reg", "res", "held"), ("target", "cls", "res_bar", "held_bar")):
        for q in TOPS:
            trades = []
            for y in years:
                th = walk["years"][str(y)][target].get(str(SCALE))
                if not th:
                    continue
                for a in judged:
                    d = D[(D["year"] == y) & (D["inst"] == a)]
                    if len(d):
                        trades.append(take(d, d["score_" + target].to_numpy(), th[str(q)], held))
            t = pd.concat(trades)
            per_inst = {insts[a]: stats(t[t["inst"] == a], span, res, held) for a in judged}
            pos = sum(v.get("net_bps", -1) > 0 for v in per_inst.values())
            report[line].append(dict(top=q, all=stats(t, span * len(judged), res, held), long=stats(t[t["side"] == 0], span * len(judged), res, held),
                                     short=stats(t[t["side"] == 1], span * len(judged), res, held),
                                     by_year={int(y): stats(t[t["year"] == y], len(judged), res, held) for y in years},
                                     instruments_positive=int(pos), instruments_with_trades=int(sum("net_bps" in v for v in per_inst.values())),
                                     by_instrument=per_inst))
            if q == 0.05:
                best.append(t.assign(line=line, name=[insts[a] for a in t["inst"]]))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    if args.trades:
        pd.concat(best).to_parquet(args.trades)
    print("\n%d instruments the models never saw, %d rows, test years %s; every bar: long %+.1f, short %+.1f bps after fees" % (
        len(judged), len(D), years, report["every_bar"]["long"]["net_bps"], report["every_bar"]["short"]["net_bps"]))
    for line in ("trend", "target"):
        for row in report[line]:
            a = row["all"]
            if "net_bps" not in a:
                continue
            print("   %-6s top %3.0f%%: n %5d (%4.0f/yr each) right %4.1f%% net %+7.1f (t %+4.1f) | long %s short %s | %s | positive on %d of %d" % (
                line, 100 * row["top"], a["n"], a["per_year"], 100 * a["right"], a["net_bps"], a["t_net"],
                "%+.1f" % row["long"]["net_bps"] if "net_bps" in row["long"] else ".", "%+.1f" % row["short"]["net_bps"] if "net_bps" in row["short"] else ".",
                " ".join("%d:%s" % (y, "%+.0f" % v["net_bps"] if "net_bps" in v else ".") for y, v in row["by_year"].items()),
                row["instruments_positive"], row["instruments_with_trades"]))


if __name__ == "__main__":
    main()
