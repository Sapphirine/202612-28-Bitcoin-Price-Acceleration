"""One model for every setup and every scale, judged on years it has not seen.

Input: the features and outcomes of ``analysis.playbook`` (bars of 5 minutes to 4 hours, both sides, one or
several instruments). Two gradient-boosted models are trained on everything before a test year:

  * the result of the managed trade after the fee, in units of the bar's volatility (buy or sell now, stop when
    wrong, leave when the move weakens);
  * which side of a symmetric barrier is reached first.

Each test year (2023 ... 2026) is scored by a model that saw only earlier data; rows whose trade could reach
into the test year are dropped from training. Thresholds are quantiles of the scores in the last nine months
before the test year. Signals are traded one position at a time on each scale.

The report shows, per scale: the result of trading the model's best 10, 5, 2 and 1 percent, the same for every
bar (the market's drift with this exit), long and short apart, year by year, and what kind of entry the model
picks (a break, a pullback that has not made a new high yet, or a move against the last bars).

    python -m analysis.playbook_model --dir results/local/pb2 --inst BTC --out results/playbook_model.json
"""
import argparse
import json
import math
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis.playbook import CAP, FEE_BPS, WARMUP

YEARS = (2023, 2024, 2025, 2026)
TOPS = (0.10, 0.05, 0.02, 0.01)
VAL_MS = 270 * 86_400_000
PARAMS = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.6, bagging_fraction=0.5, bagging_freq=1,
              lambda_l2=10.0, max_bin=127, verbose=-1, seed=7)


def load(folder, insts, scales):
    names = None
    for inst in insts:
        nm = json.load(open(os.path.join(folder, "names_%s.json" % inst)))
        names = nm if names is None else [k for k in names if k in nm] + [k for k in nm if k not in names]
    parts, X = [], []
    for a, inst in enumerate(insts):
        own = json.load(open(os.path.join(folder, "names_%s.json" % inst)))
        col = [own.index(k) if k in own else -1 for k in names]
        for scale in scales:
            meta = np.load(os.path.join(folder, "meta_%s_%d.npz" % (inst, scale)))
            end = meta["ts"] + scale * 60_000
            for s, side in enumerate(("long", "short")):
                y = np.load(os.path.join(folder, "Y_%s_%d_%s.npz" % (inst, scale, side)))
                x = np.load(os.path.join(folder, "X_%s_%d_%s.npy" % (inst, scale, side)), mmap_mode="r")
                keep = np.flatnonzero((np.arange(len(end)) >= WARMUP) & np.isfinite(y["res_base"]) & np.isfinite(y["res_bar"]))
                xx = np.full((len(keep), len(names)), np.nan, dtype=np.float32)
                for j, c in enumerate(col):
                    if c >= 0:
                        xx[:, j] = x[keep, c]
                X.append(xx)
                parts.append(pd.DataFrame({"inst": a, "scale": scale, "side": s, "bar": keep, "end": end[keep], "u": meta["u"][keep],
                                           "res": y["res_base"][keep], "held": y["held_base"][keep], "barrier": y["bar"][keep],
                                           "res_bar": y["res_bar"][keep], "held_bar": y["held_bar"][keep], "res_time": y["fwd20"][keep]}))
    return names, np.concatenate(X), pd.concat(parts, ignore_index=True)


def week_t(net, end):
    n = len(net)
    if n < 20:
        return 0.0
    mean = net.mean()
    sums = pd.Series(net - mean).groupby(end // (7 * 86_400_000)).sum().to_numpy()
    se = math.sqrt(float((sums ** 2).sum())) / n
    return float(mean / se) if se > 0 else 0.0


def stats(t, years, res="res", held="held"):
    n = len(t)
    if n < 10:
        return dict(n=int(n))
    r = t[res].to_numpy()
    net = r - FEE_BPS
    order = np.argsort(t["end"].to_numpy(), kind="stable")
    eq = np.concatenate([[0.0], np.cumsum(net[order])])
    risk = 2.0 * t["u"].to_numpy()                                        # the stop is two units away
    return dict(n=int(n), per_year=round(n / years, 1), right=round(float((r > 0).mean()), 4), beats_fee=round(float((net > 0).mean()), 4),
                gross_bps=round(float(r.mean()), 2), net_bps=round(float(net.mean()), 2), t_net=round(week_t(net, t["end"].to_numpy()), 2),
                net_in_risk=round(float((net / risk).mean()), 4), worst_bps=round(float(r.min()), 0),
                max_drawdown_bps=round(float((np.maximum.accumulate(eq) - eq).max()), 0), bars_held=round(float(t[held].mean()), 1),
                long_share=round(float((t["side"] == 0).mean()), 3))


def take(d, score, theta, held="held"):
    """One position at a time on one instrument and scale: the better side when both pass; wait until the trade is over."""
    d = d.assign(score=score)
    d = d[d["score"] >= theta].sort_values(["bar", "score"], ascending=[True, False]).drop_duplicates("bar")
    bar, held = d["bar"].to_numpy(), (d[held].to_numpy() if isinstance(held, str) else np.full(len(d), held))
    keep, free = [], -1
    for i in range(len(d)):
        if bar[i] >= free:
            keep.append(i)
            free = bar[i] + held[i] + 1
    return d.iloc[keep]


def fit_final(args, names, X, D, insts, scales, seeds, val_ms, end, horizon, thinned, can_learn, weight, targets):
    """Models for the live monitor: fitted the same way as for a test year that starts after the last bar.

    The last ``val-days`` choose the number of trees and give the thresholds (quantiles of the scores, per scale);
    everything before them is the training set. Written to the folder: one text file per target and seed,
    ``final.json`` (feature order, thresholds, settings) and ``parity.npz`` (the latest rows with their features
    and scores, so that the live monitor can check that it computes the same numbers from exchange candles)."""
    os.makedirs(args.final, exist_ok=True)
    last = int(end.max())
    sc, side, inst, bar = (D[k].to_numpy() for k in ("scale", "side", "inst", "bar"))
    val = np.flatnonzero((end >= last - val_ms) & can_learn)
    train = np.flatnonzero((end + horizon < last - val_ms) & thinned & can_learn)
    par = []
    for a in range(len(insts)):
        for s in (0, 1):
            idx = np.flatnonzero((inst == a) & (sc == max(scales)) & (side == s))
            par.append(idx[np.argsort(bar[idx])][-60:])
    par = np.concatenate(par)
    grid = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
    final = {"instruments": insts, "features": names, "scales": scales, "seeds": seeds, "params": PARAMS, "rounds": args.rounds,
             "trained_through_ms": last, "validation_from_ms": last - val_ms, "validation_days": args.val_days, "dropped": args.drop,
             "fee_bps": FEE_BPS, "exit": {"stop_units": 2.0, "trail_units": 3.0, "cap_bars": CAP, "barrier_units": 3.0},
             "unit": "exponentially weighted standard deviation (span 100) of the bar's log returns in bps, at least 0.5",
             "targets": {}}
    scores = {}
    for target, y, obj, rows_ok in targets:
        tr, va = train[rows_ok[train]], val[rows_ok[val]]
        pv, pp, trees = np.zeros(len(va)), np.zeros(len(par)), []
        for seed in seeds:
            ds = lgb.Dataset(X[tr], y[tr], weight=weight[tr], free_raw_data=True)
            dv = lgb.Dataset(X[va], y[va], weight=weight[va], reference=ds)
            model = lgb.train(dict(PARAMS, num_threads=args.threads, seed=seed, **obj), ds, args.rounds, valid_sets=[dv],
                              callbacks=[lgb.early_stopping(50, verbose=False)])
            it = max(model.best_iteration or args.rounds, 20)
            model.save_model(os.path.join(args.final, "%s_seed%d.txt" % (target, seed)), num_iteration=it)
            pv += model.predict(X[va], num_iteration=it) / len(seeds)
            pp += model.predict(X[par], num_iteration=it) / len(seeds)
            trees.append(int(it))
        per_scale = {}
        for scale in scales:
            m = sc[va] == scale
            if m.sum() > 200:
                per_scale[str(scale)] = {"theta": {str(q): float(np.quantile(pv[m], 1 - q)) for q in TOPS},
                                         "validation_quantiles": {str(q): float(np.quantile(pv[m], q)) for q in grid},
                                         "validation_rows": int(m.sum())}
        final["targets"][target] = {"objective": obj, "trees": trees, "train_rows": int(len(tr)), "validation_rows": int(len(va)), "scales": per_scale}
        scores[target] = pp
        print("   final %s: train %d, validation %d rows, trees %s" % (target, len(tr), len(va), trees), flush=True)
    np.savez_compressed(os.path.join(args.final, "parity.npz"), inst=inst[par], side=side[par], end=end[par], u=D["u"].to_numpy()[par],
                        X=X[par], **scores)
    with open(os.path.join(args.final, "final.json"), "w") as f:
        json.dump(final, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--inst", default="BTC")
    ap.add_argument("--judge", default=None, help="instruments whose trades are reported (default: all)")
    ap.add_argument("--scales", default="5,15,60,240")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--thin", default="5:3,15:2", help="scale:step, keep every step-th training row of a scale")
    ap.add_argument("--trades", default=None, help="parquet for the trades of the model's best 5 percent")
    ap.add_argument("--train", default=None, help="instruments the model learns from (default: all); the others are only judged")
    ap.add_argument("--years", default=",".join(str(y) for y in YEARS))
    ap.add_argument("--val-days", type=int, default=270)
    ap.add_argument("--seeds", default="7", help="several seeds: the scores are averaged")
    ap.add_argument("--pred", default=None, help="parquet for the scores of every test row")
    ap.add_argument("--drop", default="", help="prefixes of features to leave out, e.g. flow (not available from exchange candles)")
    ap.add_argument("--final", default=None, help="folder for models fitted on everything, with thresholds, for the live monitor")
    ap.add_argument("--save-walk", default=None, help="folder for the models of every test year, to score instruments the models never saw")
    args = ap.parse_args(argv)
    insts = args.inst.split(",")
    judge = [insts.index(k) for k in (args.judge.split(",") if args.judge else insts)]
    learn = [insts.index(k) for k in (args.train.split(",") if args.train else insts)]
    years_list = tuple(int(y) for y in args.years.split(","))
    seeds = [int(x) for x in args.seeds.split(",")]
    val_ms = args.val_days * 86_400_000
    scales = [int(x) for x in args.scales.split(",")]
    thin = {int(a): int(b) for a, b in (x.split(":") for x in args.thin.split(",") if x)}
    t0 = time.time()
    names, X, D = load(args.dir, insts, scales)
    drop = tuple(x for x in args.drop.split(",") if x)
    if drop:
        cols = [j for j, k in enumerate(names) if not k.startswith(drop)]
        X, names = np.ascontiguousarray(X[:, cols]), [names[j] for j in cols]
    D["year"] = pd.to_datetime(D["end"], unit="ms").dt.year
    y_reg = np.clip((D["res"].to_numpy() - FEE_BPS) / D["u"].to_numpy(), -5.0, 15.0)
    y_cls = (D["barrier"].to_numpy() == 1).astype(np.float64)
    y_time = np.clip((D["res_time"].to_numpy() - FEE_BPS) / (D["u"].to_numpy() * math.sqrt(20.0)), -5.0, 5.0)
    has_time = np.isfinite(y_time)
    y_time = np.where(has_time, y_time, 0.0)
    decided = D["barrier"].to_numpy() != 0
    horizon = CAP * D["scale"].to_numpy() * 60_000
    end = D["end"].to_numpy()
    step = D["scale"].map(thin).fillna(1).to_numpy().astype(np.int64)
    thinned = (D["bar"].to_numpy() % step) == 0
    weight = (1.0 / D.groupby("scale")["scale"].transform("size").to_numpy()) * step
    weight = weight / weight.mean()
    print("%d rows, %d features, %d instruments, loaded in %.0f s" % (len(D), len(names), len(insts), time.time() - t0), flush=True)
    pred_reg = np.full(len(D), np.nan)
    pred_cls = np.full(len(D), np.nan)
    pred_time = np.full(len(D), np.nan)
    theta, theta_cls, theta_time = {}, {}, {}
    gain = np.zeros(len(names))
    can_learn = D["inst"].isin(learn).to_numpy()
    walk = {"instruments": [insts[i] for i in learn], "features": names, "scales": scales, "seeds": seeds, "years": {}}
    if args.save_walk:
        os.makedirs(args.save_walk, exist_ok=True)
    for year in years_list:
        start = pd.Timestamp("%d-01-01" % year).value // 10 ** 6
        stop = pd.Timestamp("%d-01-01" % (year + 1)).value // 10 ** 6
        test = np.flatnonzero((end >= start) & (end < stop))
        val = np.flatnonzero((end >= start - val_ms) & (end + horizon < start) & can_learn)
        train = np.flatnonzero((end + horizon < start - val_ms) & thinned & can_learn)
        if len(test) == 0 or len(train) < 50_000 or len(val) < 5_000:
            continue
        for target, y, obj, rows_ok in (("reg", y_reg, dict(objective="huber", alpha=3.0), np.ones(len(D), bool)),
                                        ("cls", y_cls, dict(objective="binary"), decided),
                                        ("time", y_time, dict(objective="huber", alpha=2.0), has_time)):
            tr, va = train[rows_ok[train]], val[rows_ok[val]]
            pv, pt, it = 0.0, 0.0, 0
            for seed in seeds:
                ds = lgb.Dataset(X[tr], y[tr], weight=weight[tr], free_raw_data=True)
                dv = lgb.Dataset(X[va], y[va], weight=weight[va], reference=ds)
                model = lgb.train(dict(PARAMS, num_threads=args.threads, seed=seed, **obj), ds, args.rounds, valid_sets=[dv],
                                  callbacks=[lgb.early_stopping(50, verbose=False)])
                it = max(model.best_iteration or args.rounds, 20)
                if args.save_walk and target != "time":
                    model.save_model(os.path.join(args.save_walk, "%d_%s_seed%d.txt" % (year, target, seed)), num_iteration=it)
                pv = pv + model.predict(X[va], num_iteration=it) / len(seeds)
                pt = pt + model.predict(X[test], num_iteration=it) / len(seeds)
                if target == "reg":
                    gain += model.feature_importance("gain") / max(model.feature_importance("gain").sum(), 1e-9)
            if target == "reg":
                pred_reg[test] = pt
                for scale in scales:
                    m = D["scale"].to_numpy()[va] == scale
                    theta[(year, scale)] = {q: float(np.quantile(pv[m], 1 - q)) for q in TOPS} if m.sum() > 200 else None
            else:
                (pred_cls if target == "cls" else pred_time)[test] = pt
                store = theta_cls if target == "cls" else theta_time
                for scale in scales:
                    m = D["scale"].to_numpy()[va] == scale
                    store[(year, scale)] = {q: float(np.quantile(pv[m], 1 - q)) for q in TOPS} if m.sum() > 200 else None
            if target != "time":
                store = theta if target == "reg" else theta_cls
                walk["years"].setdefault(str(year), {})[target] = {str(scale): {str(q): v for q, v in store[(year, scale)].items()}
                                                                   for scale in scales if store.get((year, scale))}
            print("   %d %s: train %d, validation %d, test %d rows, %d trees (%.0f s)" % (year, target, len(tr), len(va), len(test), it, time.time() - t0), flush=True)
    if args.save_walk:
        with open(os.path.join(args.save_walk, "walk.json"), "w") as f:
            json.dump(walk, f, indent=1)
    scored = np.isfinite(pred_reg)
    span = (end[scored].max() - end[scored].min()) / (365.25 * 86.4e6)
    col = {k: names.index(k) for k in ("brk20", "m50", "below_hi20", "m20")}
    report = {"fee_bps": FEE_BPS, "instruments": insts, "judged_on": [insts[i] for i in judge], "features": len(names), "rows": int(len(D)),
              "learned_from": [insts[i] for i in learn], "validation_days": args.val_days, "seeds": seeds, "test_years": list(years_list), "years_scored": round(span, 2), "exit": "stop 2 units, leave on a close 3 units below the best close, at most %d bars" % CAP,
              "scales": {}, "top_features": [dict(feature=names[i], share_of_gain=round(float(gain[i] / max(gain.sum(), 1e-9)), 4))
                                             for i in np.argsort(-gain)[:20]]}
    best = []
    for scale in scales:
        S = {"levels": [], "barrier": []}
        base = D[scored & (D["scale"] == scale) & D["inst"].isin(judge)]
        S["unit_bps"] = round(float(base["u"].median()), 1)
        S["every_bar"] = {side: dict(net_bps=round(float(base[base["side"] == s]["res"].mean() - FEE_BPS), 2),
                                     right=round(float((base[base["side"] == s]["res"] > 0).mean()), 4)) for s, side in ((0, "long"), (1, "short"))}
        idx = base.index.to_numpy()
        S["rank_correlation"] = round(float(pd.Series(pred_reg[idx]).corr(pd.Series(y_reg[idx]), method="spearman")), 4)
        for q in TOPS:
            trades = []
            for year in years_list:
                th = theta.get((year, scale))
                if not th:
                    continue
                for a in judge:
                    d = base[(base["year"] == year) & (base["inst"] == a)]
                    if len(d):
                        trades.append(take(d, pred_reg[d.index.to_numpy()], th[q]))
            if not trades:
                continue
            t = pd.concat(trades)
            row = dict(top=q, all=stats(t, span * len(judge)), long=stats(t[t["side"] == 0], span * len(judge)), short=stats(t[t["side"] == 1], span * len(judge)),
                       by_year={int(y): stats(t[t["year"] == y], len(judge)) for y in years_list},
                       by_instrument={insts[a]: stats(t[t["inst"] == a], span) for a in judge} if len(judge) > 1 else None)
            ls = row["all"].get("long_share", 0.5)
            row["every_bar_same_sides_net_bps"] = round(ls * S["every_bar"]["long"]["net_bps"] + (1 - ls) * S["every_bar"]["short"]["net_bps"], 2)
            f = X[t.index.to_numpy()]
            kind = np.where(f[:, col["brk20"]] > 0, "break of the 20-bar high",
                            np.where((f[:, col["m50"]] >= 1) & (f[:, col["below_hi20"]] >= 2), "pullback in a rise, no new high yet",
                                     np.where(f[:, col["m20"]] <= -1, "against the last 20 bars", "other")))
            row["entry_kind"] = {k: dict(share=round(float((kind == k).mean()), 3), net_bps=round(float(t["res"].to_numpy()[kind == k].mean() - FEE_BPS), 2),
                                         right=round(float((t["res"].to_numpy()[kind == k] > 0).mean()), 3)) for k in np.unique(kind)}
            S["levels"].append(row)
            if q == 0.05:
                best.append(t.assign(score=pred_reg[t.index.to_numpy()], kind=kind))
        for label, pred, th_all, res, held in (("barrier_policy", pred_cls, theta_cls, "res_bar", "held_bar"), ("time_policy", pred_time, theta_time, "res_time", 20)):
            S[label] = []
            for q in TOPS:
                trades = []
                for year in years_list:
                    th = th_all.get((year, scale))
                    if not th:
                        continue
                    for a in judge:
                        d = base[(base["year"] == year) & (base["inst"] == a) & np.isfinite(base[res])]
                        if len(d):
                            trades.append(take(d, pred[d.index.to_numpy()], th[q], held))
                if not trades:
                    continue
                t = pd.concat(trades)
                if not isinstance(held, str):
                    t = t.assign(held_fix=held)
                hk = held if isinstance(held, str) else "held_fix"
                S[label].append(dict(top=q, all=stats(t, span * len(judge), res, hk), long=stats(t[t["side"] == 0], span * len(judge), res, hk),
                                     short=stats(t[t["side"] == 1], span * len(judge), res, hk),
                                     by_year={int(y): stats(t[t["year"] == y], len(judge), res, hk) for y in years_list},
                                     by_instrument={insts[a]: stats(t[t["inst"] == a], span, res, hk) for a in judge} if len(judge) > 1 else None))
        S["simple_rules_with_the_barrier_exit"] = {}
        own = X[base.index.to_numpy()]
        for label, mask in (("always buy", base["side"].to_numpy() == 0), ("always sell", base["side"].to_numpy() == 1),
                            ("with the last 500 bars", own[:, names.index("m500")] > 0), ("with the last 100 bars", own[:, names.index("m100")] > 0),
                            ("with the last 20 bars", own[:, names.index("m20")] > 0), ("against the last 20 bars", own[:, names.index("m20")] < 0)):
            tr = []
            for year in years_list:
                for a in judge:
                    d = base[mask & (base["year"].to_numpy() == year) & (base["inst"].to_numpy() == a)]
                    if len(d):
                        tr.append(take(d, np.ones(len(d)), 0.5, "held_bar"))
            if tr:
                S["simple_rules_with_the_barrier_exit"][label] = stats(pd.concat(tr), span * len(judge), "res_bar", "held_bar")
        dec = base[base["barrier"] != 0]
        if len(dec) > 500:
            p = pred_cls[dec.index.to_numpy()]
            yb = (dec["barrier"].to_numpy() == 1)
            need = float((3.0 * dec["u"].median() + FEE_BPS) / (6.0 * dec["u"].median()))
            S["barrier_auc"] = round(float(roc_auc_score(yb, p)), 4)
            for q in TOPS:
                m = p >= np.quantile(p, 1 - q)
                S["barrier"].append(dict(top=q, n=int(m.sum()), right=round(float(yb[m].mean()), 4), right_needed=round(need, 4),
                                         net_bps=round(float(dec["res_bar"].to_numpy()[m].mean() - FEE_BPS), 2)))
        report["scales"][str(scale)] = S
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    if args.final:
        fit_final(args, names, X, D, insts, scales, seeds, val_ms, end, horizon, thinned, can_learn, weight,
                  (("reg", y_reg, dict(objective="huber", alpha=3.0), np.ones(len(D), bool)), ("cls", y_cls, dict(objective="binary"), decided)))
        print("final models written to %s (%.0f s)" % (args.final, time.time() - t0), flush=True)
    if args.pred:
        D[scored].assign(score_trend=pred_reg[scored], score_barrier=pred_cls[scored], score_time=pred_time[scored]).to_parquet(args.pred)
    if args.trades and best:
        pd.concat(best).to_parquet(args.trades)

    print("\nmodel's best signals, one position at a time, test years %s, judged on %s" % (list(years_list), report["judged_on"]))
    for scale, S in report["scales"].items():
        eb = S["every_bar"]
        print("\n== %s-minute bars (unit %.0f bps) | every bar: long %+.1f, short %+.1f after fees | rank correlation %.3f | barrier AUC %s" % (
            scale, S["unit_bps"], eb["long"]["net_bps"], eb["short"]["net_bps"], S["rank_correlation"], S.get("barrier_auc")))
        for row in S["levels"]:
            a = row["all"]
            if "net_bps" not in a:
                continue
            print("   top %4.0f%%: n %5d (%5.0f/yr) right %4.1f%% net %+7.1f (t %+4.1f; same sides, every bar %+6.1f) worst %+5.0f dd %6.0f long %2.0f%% | long %s short %s | %s" % (
                100 * row["top"], a["n"], a["per_year"], 100 * a["right"], a["net_bps"], a["t_net"], row["every_bar_same_sides_net_bps"], a["worst_bps"],
                a["max_drawdown_bps"], 100 * a["long_share"], "%+.1f" % row["long"]["net_bps"] if "net_bps" in row["long"] else ".",
                "%+.1f" % row["short"]["net_bps"] if "net_bps" in row["short"] else ".",
                " ".join("%d:%s" % (y, "%+.0f" % v["net_bps"] if "net_bps" in v else ".") for y, v in row["by_year"].items())))
        lv = next((r for r in S["levels"] if r["top"] == 0.05), None)
        if lv:
            print("   kinds of entry in the top 5%: " + "; ".join("%s %.0f%% (%+.1f)" % (k, 100 * v["share"], v["net_bps"]) for k, v in lv["entry_kind"].items()))
        for label, title in (("barrier_policy", "target 3 units, stop 3 units"), ("time_policy", "hold 20 bars, no stop")):
            for row in S[label]:
                a = row["all"]
                if "net_bps" in a:
                    print("   [%s] top %3.0f%%: n %5d (%4.0f/yr) right %4.1f%% net %+7.1f (t %+4.1f) worst %+5.0f dd %6.0f | long %s short %s | %s" % (
                        title, 100 * row["top"], a["n"], a["per_year"], 100 * a["right"], a["net_bps"], a["t_net"], a["worst_bps"], a["max_drawdown_bps"],
                        "%+.1f" % row["long"]["net_bps"] if "net_bps" in row["long"] else ".", "%+.1f" % row["short"]["net_bps"] if "net_bps" in row["short"] else ".",
                        " ".join("%d:%s" % (y, "%+.0f" % v["net_bps"] if "net_bps" in v else ".") for y, v in row["by_year"].items())))
        print("   simple rules with the barrier exit: " + "; ".join("%s %+.1f (%.0f%%, t %+.1f)" % (k, v["net_bps"], 100 * v["right"], v["t_net"])
                                                                  for k, v in S["simple_rules_with_the_barrier_exit"].items() if "net_bps" in v))
        if S["barrier"]:
            print("   barrier: " + "; ".join("top %g%%: right %.1f%% (needs %.1f%%) %+.1f" % (100 * b["top"], 100 * b["right"], 100 * b["right_needed"], b["net_bps"]) for b in S["barrier"]))
    print("top features: " + ", ".join("%s %.1f%%" % (f["feature"], 100 * f["share_of_gain"]) for f in report["top_features"][:14]))


if __name__ == "__main__":
    main()
