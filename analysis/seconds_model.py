"""The follow-the-move model on 1-second data: can a model tell a real move from a fake one, in time to trade it?

Material: the decision points, features and outcomes of ``analysis.seconds_features``.

Protocol (walk-forward, nothing is scored by a model that has seen it)
    The last part of the sample is cut into blocks of days. For each block a model is trained on all days up
    to eight days before it, the eight days in between stop the training and set the thresholds, and the
    block itself is only scored. Rows whose outcome reaches into the next segment are dropped (purge).
    One model serves both sides: for a sale it reads the mirrored features.

Part 1, fixed exits. Signals are the rows whose score is in the top x% of the validation days; they are
    traded one at a time with the target and stop of the label, a market order at the open of the next
    second, and the taker fee both ways. Also reported: the same rows by how many seconds after the start
    of the move the model spoke, and what waiting 1 to 10 seconds with the order costs.

Part 2, the model decides the exit. A position is opened on a high entry score and closed when the
    direction model no longer believes in it, when a tight fixed stop is hit, or after four hours. Entry
    and exit thresholds are picked on the validation days and applied to the block. For every trade the
    report says whether the entry was a fake and whether the exit was a shake-out (the move went on).

    python -m analysis.seconds_model --dir results/local/sec --out results/seconds_model.json
"""
import argparse
import json
import math
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import roc_auc_score

FEE_BPS = 10.0
LEVERAGE = 10
DAY_MS = 86_400_000
PURGE_MS = (14_400 + 120) * 1000
LEVELS = (0.90, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999)
AGES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30)
PARAMS = dict(objective="binary", metric="auc", learning_rate=0.04, num_leaves=31, min_data_in_leaf=3000,
              feature_fraction=0.5, bagging_fraction=0.5, bagging_freq=1, lambda_l2=50.0, max_bin=63,
              num_threads=2, verbose=-1, seed=7)


class Outcomes:
    """The outcome arrays, each read from the file once."""

    def __init__(self, path):
        self.z = np.load(path)
        self.kept = {}

    def __getitem__(self, key):
        if key not in self.kept:
            self.kept[key] = self.z[key]
        return self.kept[key]


def source(name):
    """The outcome a target is built on: wr predicts the result of the w trade in bps instead of whether it pays."""
    return "w" if name == "wr" else name


def cluster_t(values, groups):
    """t-statistic of the mean with whole days as the independent units."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 10:
        return float("nan")
    s = pd.DataFrame({"v": values, "g": groups}).groupby("g")["v"].agg(["sum", "count"])
    if len(s) < 3:
        return float("nan")
    mean = values.mean()
    resid = s["sum"] - mean * s["count"]
    se = math.sqrt(len(s) / (len(s) - 1) * float((resid ** 2).sum())) / len(values)
    return float(mean / se) if se > 0 else float("nan")


def drawdown(net):
    eq = np.concatenate([[0.0], np.cumsum(net)])
    return float((np.maximum.accumulate(eq) - eq).max())


def losing_streak(net):
    best = cur = 0
    for v in net:
        cur = cur + 1 if v <= 0 else 0
        best = max(best, cur)
    return int(best)


def summary(gross, day, days_covered, extra=None):
    """The numbers reported for any list of trades; gross in bps of the position."""
    n = len(gross)
    if n == 0:
        return dict(trades=0)
    gross = np.asarray(gross, dtype=np.float64)
    net = gross - FEE_BPS
    out = dict(trades=int(n), per_day=round(n / days_covered, 2), win_before_fee=round(float((gross > 0).mean()), 4),
               win_after_fee=round(float((net > 0).mean()), 4), gross_bps=round(float(gross.mean()), 2),
               net_bps=round(float(net.mean()), 2), t_net=round(cluster_t(net, day), 2),
               avg_win_bps=round(float(gross[gross > 0].mean()), 2) if (gross > 0).any() else 0.0,
               avg_loss_bps=round(float(gross[gross <= 0].mean()), 2) if (gross <= 0).any() else 0.0,
               total_net_bps=round(float(net.sum()), 0), max_drawdown_bps=round(drawdown(net), 0),
               longest_losing_streak=losing_streak(net),
               margin_return_pct=round(float(net.sum()) * LEVERAGE / 100.0, 1),
               margin_drawdown_pct=round(drawdown(net) * LEVERAGE / 100.0, 1))
    if extra:
        out.update(extra)
    return out


def take_trades(idx, score_l, score_s, th, held_l, held_s):
    """One position at a time: the first row whose better side scores at least th, then nothing until it is over."""
    best = np.maximum(score_l, score_s)
    rows, sides, free = [], [], -1
    for r in np.flatnonzero(best >= th):
        if idx[r] < free:
            continue
        side = 1 if score_l[r] >= score_s[r] else -1
        rows.append(r)
        sides.append(side)
        free = idx[r] + 1 + (held_l[r] if side > 0 else held_s[r]) + 1
    return np.asarray(rows, dtype=np.int64), np.asarray(sides, dtype=np.int64)


@njit(cache=True)
def run_policy(idx, e_long, e_short, h_up, unit, po, ph, pl, th_in, th_out, stop_k, max_hold):
    """Open on an entry score of at least th_in; close when the direction model gives the position less than
    th_out, when the fixed stop (stop_k units from the entry) trades, or after max_hold seconds."""
    m = idx.size
    cap = m // 2 + 4
    row_in = np.empty(cap, np.int64)
    row_out = np.empty(cap, np.int64)
    side = np.empty(cap, np.int8)
    why = np.empty(cap, np.int8)
    gross = np.empty(cap, np.float64)
    held = np.empty(cap, np.int64)
    k = 0
    pos = 0
    entry = 0.0
    stop = 0.0
    t_in = 0
    r_in = 0
    last = idx[0]
    for r in range(m):
        t = idx[r]
        if pos != 0:
            hit = -1
            for j in range(last + 1, t + 1):
                if (pos > 0 and pl[j] <= stop) or (pos < 0 and ph[j] >= stop):
                    hit = j
                    break
            px = 0.0
            reason = 0
            t_out = t + 1
            if hit >= 0:
                px = stop
                reason = 3
                t_out = hit
            elif t - t_in >= max_hold or r == m - 1:
                px = po[t + 1]
                reason = 4
            else:
                q = h_up[r] if pos > 0 else 1.0 - h_up[r]
                if q < th_out:
                    px = po[t + 1]
                    reason = 1
            if reason > 0:
                row_in[k] = r_in
                row_out[k] = r
                side[k] = pos
                why[k] = reason
                gross[k] = pos * (px - entry)
                held[k] = t_out - t_in
                k += 1
                pos = 0
        if pos == 0 and r < m - 1:
            el = e_long[r]
            es = e_short[r]
            if el >= th_in and el >= es:
                pos = 1
            elif es >= th_in:
                pos = -1
            if pos != 0:
                entry = po[t + 1]
                stop = entry - pos * stop_k * unit[r]
                t_in = t + 1
                r_in = r
        last = t
    return row_in[:k], row_out[:k], side[:k], why[:k], gross[:k], held[:k]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first-test", type=float, default=0.45, help="share of the days before the first test block")
    ap.add_argument("--block", type=int, default=10, help="days per test block")
    ap.add_argument("--drop-long", action="store_true", help="leave out the features that describe the trend of the last hours")
    ap.add_argument("--targets", default="t6,d3,d6,t12,d12")
    ap.add_argument("--rounds", type=int, default=0, help="train exactly this many trees instead of stopping on the validation days")
    ap.add_argument("--val-days", type=int, default=8, help="days before each block that stop the training and set the thresholds")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--bagging", type=float, default=0.5, help="share of the training rows each tree sees")
    ap.add_argument("--save", default="", help="write the test predictions to this parquet file")
    args = ap.parse_args(argv)
    t_start = time.time()
    VAL_DAYS = args.val_days
    params = dict(PARAMS, num_threads=args.threads, bagging_fraction=args.bagging)

    info = json.load(open(os.path.join(args.dir, "info.json")))
    names = info["features"]
    use = [i for i, f in enumerate(names) if not (args.drop_long and f in info["long_context"])]
    feats = [names[i] for i in use]
    meta = pd.read_parquet(os.path.join(args.dir, "meta.parquet"))
    out = Outcomes(os.path.join(args.dir, "outcomes.npz"))
    F0 = np.load(os.path.join(args.dir, "F0.npy"), mmap_mode="r")
    F1 = np.load(os.path.join(args.dir, "F1.npy"), mmap_mode="r")
    po, ph, pl = (np.load(os.path.join(args.dir, k + ".npy")) for k in ("po", "ph", "pl"))
    idx = meta["idx"].to_numpy()
    ts = meta["ts"].to_numpy()
    unit = meta["unit"].to_numpy().astype(np.float64)
    age = meta["thr_age"].to_numpy()
    day = ts // DAY_MS
    days = np.unique(day)
    sec = ts // 1000
    train_pick = ((sec % 10 == 0) & meta["grid"].to_numpy()) | (age <= 30)
    coin = np.random.default_rng(3).integers(0, 2, len(meta))
    targets = [t for t in args.targets.split(",") if source(t) in info["targets"]]

    first = days[int(round(len(days) * args.first_test))]
    blocks = [(int(a), int(min(a + args.block, days[-1] + 1))) for a in range(int(first), int(days[-1]) + 1, args.block)]
    if blocks[-1][1] - blocks[-1][0] < args.block // 2 and len(blocks) > 1:        # a short last block joins the one before
        blocks[-2] = (blocks[-2][0], blocks[-1][1])
        blocks.pop()

    def matrix(F, rows):
        return np.ascontiguousarray(F[rows][:, use])

    preds = []                                   # per block: rows and scores for validation and test
    models = {}
    size_check = []
    for a, b in blocks:
        te = np.flatnonzero((day >= a) & (day < b))
        va = np.flatnonzero((day >= a - VAL_DAYS) & (day < a) & (ts < a * DAY_MS - PURGE_MS))
        tr = np.flatnonzero((day < a - VAL_DAYS) & (ts < (a - VAL_DAYS) * DAY_MS - PURGE_MS) & train_pick)
        Xtr = matrix(F0, tr)
        flip = coin[tr] == 1
        Xtr[flip] = matrix(F1, tr[flip])
        vs = va[train_pick[va]]
        Xvs = np.vstack([matrix(F0, vs), matrix(F1, vs)])
        Xva = (matrix(F0, va), matrix(F1, va))
        Xte = (matrix(F0, te), matrix(F1, te))
        dtr = lgb.Dataset(Xtr, label=np.zeros(len(tr)), feature_name=feats, free_raw_data=False)
        dvs = lgb.Dataset(Xvs, label=np.zeros(len(Xvs)), reference=dtr, free_raw_data=False)
        block = dict(a=a, b=b, va=va, te=te, scores={})
        for name in targets:
            spec = info["targets"][source(name)]
            floor = spec.get("label_min", 0.0)                         # "good" means more than this many bps
            rl_, rs_ = out[source(name) + "_long_1"], out[source(name) + "_short_1"]
            if name == "wr":                                           # the result itself, with the tails pulled in
                yl, ys = np.clip(rl_, -60.0, 150.0), np.clip(rs_, -60.0, 150.0)
                fit = dict(params, objective="huber", alpha=30.0, metric="l2")
            else:
                yl, ys = (rl_ > floor).astype(np.float32), (rs_ > floor).astype(np.float32)
                fit = params
            dtr.set_label(np.where(flip, ys[tr], yl[tr]))
            dvs.set_label(np.concatenate([yl[vs], ys[vs]]))
            if args.rounds > 0:
                model = lgb.train(fit, dtr, args.rounds)
                it = args.rounds
            else:
                model = lgb.train(fit, dtr, 500, valid_sets=[dvs], callbacks=[lgb.early_stopping(50, verbose=False)])
                it = model.best_iteration
            yl, ys = (rl_ > floor).astype(np.float32), (rs_ > floor).astype(np.float32)       # for the AUC below
            sc = {}
            for part, X in (("va", Xva), ("te", Xte)):
                sl, ss = model.predict(X[0], num_iteration=it), model.predict(X[1], num_iteration=it)
                if spec["target"] == spec["stop"]:                                        # symmetric: one probability
                    sl = 0.5 * (sl + 1.0 - ss)
                    ss = 1.0 - sl
                sc[part] = (sl.astype(np.float32), ss.astype(np.float32))
            block["scores"][name] = sc
            models[name] = model
            auc = roc_auc_score(np.concatenate([yl[te], ys[te]]), np.concatenate(sc["te"]))
            print("block %s..%s  %-3s  train %d rows, %d trees, AUC on the block %.3f   (%.0f s)" % (
                pd.Timestamp(a * DAY_MS, unit="ms").date(), pd.Timestamp((b - 1) * DAY_MS, unit="ms").date(), name, len(tr), it, auc,
                time.time() - t_start), flush=True)
        if "d6" in targets:                     # control: is a large move, either way, about to happen?
            big = (out["d6_long_held"] < 900).astype(np.float32)
            dtr.set_label(big[tr])
            dvs.set_label(np.concatenate([big[vs], big[vs]]))
            model = lgb.train(params, dtr, 150)
            it = 150
            size_check.append((big[te], 0.5 * (model.predict(Xte[0], num_iteration=it) + model.predict(Xte[1], num_iteration=it))))
        preds.append(block)
        del Xtr, Xvs, Xva, Xte, dtr, dvs

    test_days = sum(b - a for a, b in blocks)
    report = {"data": {"days": int(len(days)), "first_day": str(pd.Timestamp(int(ts[0]), unit="ms").date()),
                       "last_day": str(pd.Timestamp(int(ts[-1]), unit="ms").date()), "decision_points": int(len(meta)),
                       "episodes_per_day": round(int(meta.loc[meta["thr_age"] <= 60, "thr_start"].nunique()) / len(days), 1),
                       "unit_bps_quantiles": info["unit_bps_quantiles"], "features": len(feats),
                       "long_context_dropped": bool(args.drop_long)},
              "protocol": {"blocks": [[str(pd.Timestamp(a * DAY_MS, unit="ms").date()), str(pd.Timestamp((b - 1) * DAY_MS, unit="ms").date())] for a, b in blocks],
                           "test_days": int(test_days), "validation_days": VAL_DAYS, "fee_bps": FEE_BPS, "leverage": LEVERAGE},
              "targets": {}}

    te_all = np.concatenate([blk["te"] for blk in preds])
    if size_check:
        report["size_control"] = {
            "question": "does price move 6 units either way within 15 minutes",
            "base_rate": round(float(np.concatenate([x[0] for x in size_check]).mean()), 4),
            "auc": round(float(roc_auc_score(np.concatenate([x[0] for x in size_check]), np.concatenate([x[1] for x in size_check]))), 4)}
        print("\ncontrol, a large move either way within 15 minutes: AUC %.3f" % report["size_control"]["auc"], flush=True)
    # no model: go with (or against) the direction of the last 5 minutes, hour and day at every routine decision point
    grid_rows = te_all[meta["grid"].to_numpy()[te_all]]
    report["baselines"] = {}
    for feat in ("z_300", "z_3600", "z_86400"):
        side = np.sign(np.asarray(F0[grid_rows, names.index(feat)]))
        report["baselines"][feat] = {
            name: dict(right=round(float((np.where(side > 0, out[name + "_long_1"][grid_rows], out[name + "_short_1"][grid_rows]) > 0).mean()), 4),
                       gross_bps=round(float(np.where(side > 0, out[name + "_long_1"][grid_rows], out[name + "_short_1"][grid_rows]).mean()), 3))
            for name in sorted({source(t) for t in targets})}
    # what a second costs: follow a move from its first second, and send the order d seconds later
    starts = te_all[age[te_all] == 0]
    way = np.sign(np.asarray(F0[starts, names.index("thr_move")]))
    report["cost_of_waiting_after_a_start"] = []
    for d in (2, 3, 4, 5, 6, 8, 11):
        gave = way * (po[idx[starts] + d] - po[idx[starts] + 1])
        report["cost_of_waiting_after_a_start"].append(dict(extra_seconds=d - 1, mean_bps=round(float(gave.mean()), 3),
                                                            median_bps=round(float(np.median(gave)), 3),
                                                            worst_tenth_bps=round(float(np.quantile(gave, 0.9)), 2),
                                                            moves=int(len(gave))))

    # ---- part 1: the label's own target and stop -------------------------------------------------------------
    for name in targets:
        spec = info["targets"][source(name)]
        rl, rs = out[source(name) + "_long_1"], out[source(name) + "_short_1"]
        hl, hs = out[source(name) + "_long_held"], out[source(name) + "_short_held"]
        sl_all = np.concatenate([blk["scores"][name]["te"][0] for blk in preds])
        ss_all = np.concatenate([blk["scores"][name]["te"][1] for blk in preds])
        floor = spec.get("label_min", 0.0)
        row = dict(target_units=spec["target"], stop_units=spec["stop"], limit_s=spec["limit_s"], good_means_more_than_bps=floor,
                   base_rate=round(float(np.concatenate([rl[te_all] > floor, rs[te_all] > floor]).mean()), 4),
                   auc=round(float(roc_auc_score(np.concatenate([rl[te_all] > floor, rs[te_all] > floor]), np.concatenate([sl_all, ss_all]))), 4),
                   every_row_gross_bps=round(float(np.concatenate([rl[te_all], rs[te_all]]).mean()), 3), levels=[])
        for q in LEVELS:
            g, d, sd, hold, tgt, hits_n, hits = [], [], [], [], [], 0, 0
            for blk in preds:
                vl, vsn = blk["scores"][name]["va"]
                th = float(np.quantile(np.maximum(vl, vsn), q))
                sl, ss = blk["scores"][name]["te"]
                te = blk["te"]
                over_l, over_s = sl >= th, (ss >= th) & (ss > sl)
                hits_n += int(over_l.sum() + over_s.sum())
                hits += int((rl[te][over_l] > 0).sum() + (rs[te][over_s] > 0).sum())
                rows, sides = take_trades(idx[te], sl, ss, th, hl[te], hs[te])
                if len(rows):
                    r = te[rows]
                    g.append(np.where(sides > 0, rl[r], rs[r]))
                    d.append(day[r])
                    sd.append(sides)
                    hold.append(np.where(sides > 0, hl[r], hs[r]))
                    tgt.append(unit[r])
            if not g:
                row["levels"].append(dict(top_share=round(1 - q, 4), trades=0))
                continue
            g, d, sd, hold, tgt = (np.concatenate(x) for x in (g, d, sd, hold, tgt))
            need = (spec["stop"] * tgt.mean() + FEE_BPS) / ((spec["target"] + spec["stop"]) * tgt.mean()) if spec["target"] > 0 else float("nan")
            row["levels"].append(summary(g, d, test_days, dict(
                top_share=round(1 - q, 4), rows_over=hits_n, rows_right=round(hits / max(hits_n, 1), 4),
                long_share=round(float((sd > 0).mean()), 3), seconds_held=round(float(np.median(hold)), 0),
                target_bps=round(float(spec["target"] * tgt.mean()), 1), stop_bps=round(float(spec["stop"] * tgt.mean()), 1),
                win_rate_needed=round(float(need), 4))))
        # by seconds since the move started, and by how long the order waits (rows over the top-2% threshold)
        ages, delays = [], []
        over = []
        for blk in preds:
            vl, vsn = blk["scores"][name]["va"]
            th = float(np.quantile(np.maximum(vl, vsn), 0.98))
            sl, ss = blk["scores"][name]["te"]
            te = blk["te"]
            pick_l, pick_s = sl >= th, (ss >= th) & (ss > sl)
            over.append((te[pick_l], np.ones(int(pick_l.sum()), dtype=np.int64)))
            over.append((te[pick_s], -np.ones(int(pick_s.sum()), dtype=np.int64)))
        o_rows = np.concatenate([x[0] for x in over])
        o_side = np.concatenate([x[1] for x in over])
        f_move = np.asarray(F0[te_all, names.index("thr_move")])
        for a_ in AGES:
            m = age[o_rows] == a_
            res = np.where(o_side[m] > 0, rl[o_rows[m]], rs[o_rows[m]])
            base = age[te_all] == a_
            follow = np.where(f_move[base] > 0, rl[te_all[base]], rs[te_all[base]])        # no model: go with the move
            ages.append(dict(seconds_after_start=a_, model_rows=int(m.sum()),
                             model_right=round(float((res > 0).mean()), 4) if m.any() else None,
                             model_gross_bps=round(float(res.mean()), 2) if m.any() else None,
                             every_move_rows=int(base.sum()), every_move_right=round(float((follow > 0).mean()), 4) if base.any() else None,
                             every_move_gross_bps=round(float(follow.mean()), 2) if base.any() else None))
        for dly in spec["delays"]:
            dl, ds = out["%s_long_%d" % (source(name), dly)], out["%s_short_%d" % (source(name), dly)]
            res = np.where(o_side > 0, dl[o_rows], ds[o_rows])
            wait = np.where(o_side > 0, 1.0, -1.0) * (po[idx[o_rows] + dly] - po[idx[o_rows] + 1])
            delays.append(dict(seconds_waited=dly, rows=int(len(res)), right=round(float((res > 0).mean()), 4),
                               gross_bps=round(float(res.mean()), 2), price_given_up_bps=round(float(wait.mean()), 2)))
        row["by_seconds_after_start"] = ages
        row["by_order_delay"] = delays
        imp = pd.Series(models[name].feature_importance("gain"), index=feats).sort_values(ascending=False)
        row["top_features"] = [(k, round(float(v / imp.sum()), 4)) for k, v in imp.head(15).items()]
        report["targets"][name] = row
        print("\n%s: %g units for, %g against; base rate %.1f%%, AUC %.3f" % (name, spec["target"], spec["stop"], 100 * row["base_rate"], row["auc"]), flush=True)
        for lv in row["levels"]:
            if lv.get("trades", 0) >= 5:
                print("   top %5.2f%%: %5d trades (%.1f a day), right %.1f%% (needs %.1f%%), %+6.2f before and %+6.2f bps after fees (t %+.1f), drawdown %.0f%% of margin" % (
                    100 * lv["top_share"], lv["trades"], lv["per_day"], 100 * lv["win_before_fee"], 100 * lv["win_rate_needed"], lv["gross_bps"],
                    lv["net_bps"], lv["t_net"], lv["margin_drawdown_pct"]), flush=True)

    # ---- part 2: the model decides the exit ---------------------------------------------------------------------
    entries = [t for t in ("t6", "d6", "d3", "w", "wr") if t in targets]
    holds = [t for t in ("d3", "d6") if t in targets]
    grid = [(e, q, h, o, s) for e in entries for q in (0.98, 0.99, 0.995, 0.998) for h in holds for o in (0.5, 0.45, 0.4) for s in (2.0, 3.0, 6.0)]
    results = {g: [] for g in grid}
    chosen = []
    for blk in preds:
        best, best_cfg = -1e18, None
        for part in ("va", "te"):
            rows = blk[part]
            for cfg in (grid if part == "va" else grid):
                e, q, h, o, s = cfg
                th = float(np.quantile(np.maximum(*blk["scores"][e]["va"]), q))
                el, es = blk["scores"][e][part]
                hu = blk["scores"][h][part][0]
                r_in, r_out, side, why, gross, held = run_policy(idx[rows], el.astype(np.float64), es.astype(np.float64), hu.astype(np.float64),
                                                                 unit[rows], po, ph, pl, th, o, s, 14_400)
                if part == "va":
                    score = float((gross - FEE_BPS).sum()) if len(gross) >= 10 else -1e17
                    if score > best:
                        best, best_cfg = score, cfg
                else:
                    results[cfg].append((rows[r_in], rows[r_out], side, why, gross, held))
        chosen.append(best_cfg)

    def policy_stats(parts, hold_name):
        r_in, r_out, side, why, gross, held = (np.concatenate([p[i] for p in parts]) for i in range(6))
        if len(gross) == 0:
            return dict(trades=0)
        hl_, hs_ = out[hold_name + "_long_1"], out[hold_name + "_short_1"]
        went_on = np.where(side > 0, hl_[r_out], hs_[r_out]) > 0           # after the exit the move continued
        entry_ok = np.where(side > 0, hl_[r_in], hs_[r_in]) > 0
        model_exit = why == 1
        return summary(gross, day[r_in], test_days, dict(
            long_share=round(float((side > 0).mean()), 3), seconds_held_median=round(float(np.median(held)), 0),
            exits_by_model=round(float(model_exit.mean()), 3), exits_by_stop=round(float((why == 3).mean()), 3),
            exits_by_time=round(float((why == 4).mean()), 3),
            entries_that_were_fakes=round(float(1 - entry_ok.mean()), 4),
            shaken_out=round(float(went_on[why != 4].mean()), 4) if (why != 4).any() else None,
            shaken_out_at_model_exits=round(float(went_on[model_exit].mean()), 4) if model_exit.any() else None,
            shaken_out_at_stops=round(float(went_on[why == 3].mean()), 4) if (why == 3).any() else None))

    picked = [results[c][i] for i, c in enumerate(chosen)]
    by_cfg = []
    for cfg in grid:
        st = policy_stats(results[cfg], cfg[2])
        by_cfg.append(dict(entry=cfg[0], entry_top_share=round(1 - cfg[1], 4), hold=cfg[2], exit_below=cfg[3], stop_units=cfg[4], **st))
    nets = np.array([c["net_bps"] for c in by_cfg if c.get("trades", 0) >= 30])
    report["policy"] = {
        "chosen_on_validation": [dict(entry=c[0], entry_top_share=round(1 - c[1], 4), hold=c[2], exit_below=c[3], stop_units=c[4]) for c in chosen],
        "result": policy_stats(picked, chosen[0][2]),
        "all_settings": {"count": len(by_cfg), "with_30_trades": int(len(nets)), "positive_after_fee": int((nets > 0).sum()),
                         "best_net_bps": round(float(nets.max()), 2) if len(nets) else None,
                         "median_net_bps": round(float(np.median(nets)), 2) if len(nets) else None,
                         "best_gross_bps": round(float(max(c["gross_bps"] for c in by_cfg if c.get("trades", 0) >= 30)), 2) if len(nets) else None},
        "settings": sorted(by_cfg, key=lambda c: -c.get("net_bps", -1e9))[:25]}
    r = report["policy"]["result"]
    print("\nmodel-driven exit, settings picked on validation days:", report["policy"]["chosen_on_validation"], flush=True)
    if r.get("trades", 0):
        print("   %d trades (%.1f a day), win %.1f%% before / %.1f%% after fees, %+.2f before and %+.2f bps after fees (t %+.1f); fake entries %.1f%%, shaken out %.1f%%; drawdown %.0f%% of margin" % (
            r["trades"], r["per_day"], 100 * r["win_before_fee"], 100 * r["win_after_fee"], r["gross_bps"], r["net_bps"], r["t_net"],
            100 * r["entries_that_were_fakes"], 100 * (r["shaken_out"] or 0), r["margin_drawdown_pct"]), flush=True)
    print("   all %d settings: %d positive after fees, best %s, median %s bps" % (
        len(by_cfg), report["policy"]["all_settings"]["positive_after_fee"], report["policy"]["all_settings"]["best_net_bps"],
        report["policy"]["all_settings"]["median_net_bps"]), flush=True)

    if args.save:
        cols = {"ts": np.concatenate([ts[blk["te"]] for blk in preds]), "thr_age": np.concatenate([age[blk["te"]] for blk in preds])}
        for name in targets:
            cols[name + "_long"] = np.concatenate([blk["scores"][name]["te"][0] for blk in preds])
            cols[name + "_short"] = np.concatenate([blk["scores"][name]["te"][1] for blk in preds])
        pd.DataFrame(cols).to_parquet(args.save)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("done in %.0f s" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
