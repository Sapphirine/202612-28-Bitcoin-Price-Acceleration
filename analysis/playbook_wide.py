"""Four-hour signals learned from many instruments, judged on instruments and years the model never saw.

``analysis.playbook_new`` showed that models trained on eleven instruments rank the bars of forty others as well as
their own, but take the wrong side on instruments that kept falling. Here the model learns from a wide set, and the
test stays out of sample twice: the instruments are split into groups; for every test year and every group, a model
is fitted on the other groups' bars before that year (the last months choose the number of trees and the
thresholds) and scores the bars of the held-out group in that year. No instrument is ever scored by a model that
saw it, and no bar by a model that saw its year.

Bars are the exchange's 4-hour candles; features are the same function as everywhere else, without taker flow.

    python -m analysis.playbook_wide --top 60 --cache bars_folder --out results/playbook_wide.json
"""
import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from analysis.playbook import CAP, FEE_BPS
from analysis.playbook_model import PARAMS, TOPS, stats, take
from analysis.playbook_new import BAR, SCALE, bars_from, candles, frame, universe

MAJORS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LTC", "BCH", "LINK", "AVAX", "DOT")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=60, help="how many instruments, by turnover today")
    ap.add_argument("--inst", default=None, help="instead of the turnover ranking: these instruments, in this order")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--listed-before", default="2023-07-01")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--years", default="2023,2024,2025,2026")
    ap.add_argument("--val-days", type=int, default=180)
    ap.add_argument("--seeds", default="7,1,2")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--trades", default=None)
    args = ap.parse_args(argv)
    years, seeds, val_ms = [int(y) for y in args.years.split(",")], [int(x) for x in args.seeds.split(",")], args.val_days * 86_400_000
    chosen = [(k, None, None) for k in args.inst.split(",")] if args.inst else universe(set(), args.top, pd.Timestamp(args.listed_before).value // 10 ** 6)
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    frames, Xs, info, names, insts, t0 = [], [], {}, None, [], time.time()
    for name, usd, listed in chosen:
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
        if names is None:
            D, X, names = frame(B)
        else:
            D, X = frame(B, names)
        D["inst"] = len(insts)
        insts.append(name)
        frames.append(D)
        Xs.append(X)
        info[name] = dict(bars=int(len(ts)), missing_bars=missing, first=str(pd.to_datetime(ts[0], unit="ms"))[:10], fold=(len(insts) - 1) % args.folds,
                          turnover_24h_usd=None if usd is None else round(usd))
    D, X = pd.concat(frames, ignore_index=True), np.concatenate(Xs)
    del frames, Xs
    D["year"] = pd.to_datetime(D["end"], unit="ms").dt.year
    D["fold"] = D["inst"] % args.folds                    # instruments are ordered by turnover: every group has large and small ones
    end, inst, fold, yr = (D[k].to_numpy() for k in ("end", "inst", "fold", "year"))
    y_reg = np.clip((D["res"].to_numpy() - FEE_BPS) / D["u"].to_numpy(), -5.0, 15.0)
    y_cls = (D["barrier"].to_numpy() == 1).astype(np.float64)
    decided = D["barrier"].to_numpy() != 0
    horizon = CAP * BAR
    print("%d instruments, %d rows, %d features, loaded in %.0f s" % (len(insts), len(D), len(names), time.time() - t0), flush=True)
    pred = {"reg": np.full(len(D), np.nan), "cls": np.full(len(D), np.nan)}
    theta = {"reg": {}, "cls": {}}
    gain = np.zeros(len(names))
    for year in years:
        start = pd.Timestamp("%d-01-01" % year).value // 10 ** 6
        stop = pd.Timestamp("%d-01-01" % (year + 1)).value // 10 ** 6
        for f in range(args.folds):
            test = np.flatnonzero((fold == f) & (end >= start) & (end < stop))
            val = np.flatnonzero((fold != f) & (end >= start - val_ms) & (end + horizon < start))
            train = np.flatnonzero((fold != f) & (end + horizon < start - val_ms))
            if len(test) == 0 or len(train) < 20_000 or len(val) < 2_000:
                continue
            for target, y, obj, ok in (("reg", y_reg, dict(objective="huber", alpha=3.0), np.ones(len(D), bool)), ("cls", y_cls, dict(objective="binary"), decided)):
                tr, va = train[ok[train]], val[ok[val]]
                pv, pt, it = 0.0, 0.0, 0
                for seed in seeds:
                    ds = lgb.Dataset(X[tr], y[tr], free_raw_data=True)
                    dv = lgb.Dataset(X[va], y[va], reference=ds)
                    model = lgb.train(dict(PARAMS, num_threads=args.threads, seed=seed, **obj), ds, args.rounds, valid_sets=[dv],
                                      callbacks=[lgb.early_stopping(50, verbose=False)])
                    it = max(model.best_iteration or args.rounds, 20)
                    pv = pv + model.predict(X[va], num_iteration=it) / len(seeds)
                    pt = pt + model.predict(X[test], num_iteration=it) / len(seeds)
                    if target == "reg":
                        gain += model.feature_importance("gain") / max(model.feature_importance("gain").sum(), 1e-9)
                pred[target][test] = pt
                theta[target][(year, f)] = {q: float(np.quantile(pv, 1 - q)) for q in TOPS}
                print("   %d group %d %s: train %d, validation %d, test %d rows, %d trees (%.0f s)" % (year, f, target, len(tr), len(va), len(test), it, time.time() - t0), flush=True)
    scored = np.isfinite(pred["reg"])
    S = D[scored].assign(score_reg=pred["reg"][scored], score_cls=pred["cls"][scored])
    span = (S["end"].max() - S["end"].min()) / (365.25 * 86.4e6)
    judged = sorted(S["inst"].unique())
    eb = {side: dict(net_bps=round(float(S[S["side"] == s]["res"].mean() - FEE_BPS), 2), right=round(float((S[S["side"] == s]["res"] > 0).mean()), 4))
          for s, side in ((0, "long"), (1, "short"))}
    report = {"fee_bps": FEE_BPS, "scale_minutes": SCALE, "folds": args.folds, "test_years": years, "seeds": seeds, "validation_days": args.val_days,
              "rows": int(len(D)), "features": len(names), "instruments": {k: info[k] for k in insts}, "skipped": {k: v for k, v in info.items() if "skipped" in v},
              "every_bar": eb, "trend": [], "target": [],
              "top_features": [dict(feature=names[i], share_of_gain=round(float(gain[i] / max(gain.sum(), 1e-9)), 4)) for i in np.argsort(-gain)[:20]]}
    best = []
    major = np.asarray([k in MAJORS for k in insts])
    for line, target, res, held in (("trend", "reg", "res", "held"), ("target", "cls", "res_bar", "held_bar")):
        for q in TOPS:
            trades = []
            for (year, f), th in theta[target].items():
                for a in judged:
                    if a % args.folds != f:
                        continue
                    d = S[(S["year"] == year) & (S["inst"] == a)]
                    if len(d):
                        trades.append(take(d, d["score_" + target].to_numpy(), th[q], held))
            t = pd.concat(trades)
            per_inst = {insts[a]: stats(t[t["inst"] == a], span, res, held) for a in judged}
            ls = float((t["side"] == 0).mean())
            base = ls * eb["long"]["net_bps"] + (1 - ls) * eb["short"]["net_bps"]
            is_major = major[t["inst"].to_numpy()]
            row = dict(top=q, all=stats(t, span * len(judged), res, held), long=stats(t[t["side"] == 0], span * len(judged), res, held),
                       short=stats(t[t["side"] == 1], span * len(judged), res, held),
                       every_bar_same_sides_net_bps=round(base, 2),
                       by_year={int(y): stats(t[t["year"] == y], len(judged), res, held) for y in years},
                       by_group={int(f): stats(t[t["fold"] == f], span * int((np.asarray(judged) % args.folds == f).sum()), res, held) for f in range(args.folds)},
                       eleven_majors=stats(t[is_major], span * int(major[judged].sum()), res, held),
                       others=stats(t[~is_major], span * int((~major[judged]).sum()), res, held),
                       instruments_positive=int(sum(v.get("net_bps", -1) > 0 for v in per_inst.values())),
                       instruments_with_trades=int(sum("net_bps" in v for v in per_inst.values())), by_instrument=per_inst)
            report[line].append(row)
            if line == "trend":
                best.append(t.assign(line=line, top=q, name=[insts[a] for a in t["inst"]]))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    if args.trades:
        pd.concat(best).to_parquet(args.trades)
    print("\n%d instruments in %d groups, each scored by models that never saw it; test years %s; every bar: long %+.1f, short %+.1f bps after fees" % (
        len(judged), args.folds, years, eb["long"]["net_bps"], eb["short"]["net_bps"]))
    for line in ("trend", "target"):
        for row in report[line]:
            a = row["all"]
            if "net_bps" not in a:
                continue
            g = lambda d: "%+.1f" % d["net_bps"] if "net_bps" in d else "."
            print("   %-6s top %3.0f%%: n %5d (%4.0f/yr each) right %4.1f%% net %+7.1f (t %+4.1f; same sides, every bar %+6.1f) | long %s short %s | %s | majors %s (t %s) others %s (t %s) | positive on %d of %d" % (
                line, 100 * row["top"], a["n"], a["per_year"], 100 * a["right"], a["net_bps"], a["t_net"], row["every_bar_same_sides_net_bps"], g(row["long"]), g(row["short"]),
                " ".join("%d:%s" % (y, "%+.0f" % v["net_bps"] if "net_bps" in v else ".") for y, v in row["by_year"].items()),
                g(row["eleven_majors"]), row["eleven_majors"].get("t_net"), g(row["others"]), row["others"].get("t_net"),
                row["instruments_positive"], row["instruments_with_trades"]))
    print("top features: " + ", ".join("%s %.1f%%" % (x["feature"], 100 * x["share_of_gain"]) for x in report["top_features"][:12]))


if __name__ == "__main__":
    main()
