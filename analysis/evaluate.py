"""Models and policies: the numbers quoted in the report and the slides, and the settings of the live job.

Reads   results/mllib/<mode>/predictions/*.parquet and .../report/*.txt   Spark MLlib, validation and test years
        results/seq/<mode>/{predictions.parquet,metrics.json}             sequence models (optional)
        results/candle_gpt/candle_gpt.json                                next-candle language model (optional)
        results/{intuition,exits,timeframes,direction,seconds,seconds_strategy,barriers,seconds_*}.json   written by their own scripts (optional)
        the raw candles, for the policy simulation
Writes  results/summary.json and results/live.json

Every threshold is fixed on the validation year (2025) and applied unchanged to the test year (2026).

    python -m analysis.evaluate --results results --raw 'data/raw/*.csv.gz'
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis.build_local import read_raw
from analysis.policy import Market, candidates_by_bar, run, summarise
from btcx.config import DEFAULT
from btcx.indicators import regularize

KEYS = ["ts", "dir", "etype", "wave"]
NAMES = {"p_lr": "Logistic regression (MLlib)", "p_rf": "Random forest (MLlib)", "p_gbt": "Gradient-boosted trees (MLlib)",
         "p_tab": "MLP on features (PyTorch)", "p_seq": "Transformer on bars (PyTorch)",
         "p_seq_tab": "Transformer + features (PyTorch)"}
SHARES = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
FEE_TAKER_RT = 2 * DEFAULT.fee_taker          # market order in, market order out
FEE_MAKER_RT = 2 * DEFAULT.fee_maker          # the floor: resting orders on both sides
DAY_MS = 86_400_000


def load_pred(root, mode):
    files = glob.glob(os.path.join(root, "mllib", mode, "predictions", "*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    seq_file = os.path.join(root, "seq", mode, "predictions.parquet")
    if os.path.exists(seq_file):
        seq = pd.read_parquet(seq_file)
        cols = [c for c in ("p_seq", "p_tab", "p_seq_tab") if c in seq.columns]
        df = df.merge(seq[KEYS + cols], on=KEYS, how="left", validate="one_to_one")
    return df.sort_values(["ts", "etype"]).reset_index(drop=True)


def stats(sel, days):
    g = sel["gross_ret"].to_numpy()
    if len(g) == 0:
        return dict(trades=0)
    win, loss = g[g > 0], g[g <= 0]
    return dict(trades=int(len(g)), per_day=round(len(g) / days, 2), gross_bps=round(1e4 * g.mean(), 3),
                net_bps_taker=round(1e4 * (g.mean() - FEE_TAKER_RT), 3), net_bps_maker=round(1e4 * (g.mean() - FEE_MAKER_RT), 3),
                win_gross=round(float((g > 0).mean()), 4), win_net_taker=round(float((g > FEE_TAKER_RT).mean()), 4),
                avg_win_bps=round(1e4 * win.mean(), 2) if len(win) else None,
                avg_loss_bps=round(1e4 * loss.mean(), 2) if len(loss) else None,
                t_gross=round(float(g.mean() / (g.std(ddof=1) / np.sqrt(len(g)))), 2) if len(g) > 2 else None,
                bars=round(float(sel["bars_held"].mean()), 1), atr_bps=round(float(sel["f_natr_bps"].median()), 2))


def slices(df, col):
    """The top share of candidates by model score: cut-offs from the validation year, results on the test year."""
    val, test = df[df.split == "val"], df[df.split == "test"]
    days = (test.ts.max() - test.ts.min()) / DAY_MS
    rows = []
    for share in SHARES:
        cut = -np.inf if share == 1.0 else float(np.quantile(val[col], 1 - share))
        row = dict(top_share=share, cut=None if share == 1.0 else round(cut, 4))
        row.update(stats(test[test[col] >= cut], days))
        rows.append(row)
    return rows


def evaluate_mode(root, mode):
    df = load_pred(root, mode)
    out = {"events": {s: dict(n=int((df.split == s).sum()), positive_rate=round(float(df[df.split == s].label.mean()), 4))
                      for s in ("val", "test")}, "models": {}}
    report = glob.glob(os.path.join(root, "mllib", mode, "report", "*.txt"))
    rep = json.loads(open(report[0]).read()) if report else {"models": {}, "splits": {}}
    if rep.get("splits"):
        out["events"]["train"] = dict(n=int(rep["splits"]["train"][0]), positive_rate=round(rep["splits"]["train"][1], 4))
    for col in [c for c in NAMES if c in df.columns and df[c].notna().all()]:
        auc = {s: round(float(roc_auc_score(df[df.split == s].label, df[df.split == s][col])), 4) for s in ("val", "test")}
        fit = rep["models"].get(col[2:], {})
        if "auc" in fit:
            auc["train"] = fit["auc"]["train"]
        out["models"][col] = dict(name=NAMES[col], auc=auc, fit_seconds=fit.get("fit_seconds"), slices_test=slices(df, col))
    out["importance_gbt"] = rep["models"].get("gbt", {}).get("importance", [])[:20]
    test = df[df.split == "test"]
    q = pd.qcut(test["p_gbt"], 10, labels=False, duplicates="drop")
    out["calibration_test"] = [dict(decile=int(k) + 1, mean_prob=round(float(g.p_gbt.mean()), 4),
                                    realised=round(float(g.label.mean()), 4), gross_bps=round(1e4 * float(g.gross_ret.mean()), 2),
                                    avg_abs_bps=round(1e4 * float(g.gross_ret.abs().mean()), 2), n=int(len(g)))
                               for k, g in test.groupby(q)]
    seq_metrics = os.path.join(root, "seq", mode, "metrics.json")
    if os.path.exists(seq_metrics):
        m = json.load(open(seq_metrics))
        out["seq_fit"] = {k: {kk: vv for kk, vv in v.items() if kk != "history"} for k, v in m["variants"].items()}
        out["seq_device"] = m.get("device")
    return df, out


def curve(trades, fee_rt, points=250):
    if trades.empty:
        return dict(ts=[], cum_pct=[])
    cum = 100 * np.cumsum(trades["gross_ret"].to_numpy() - fee_rt)
    keep = np.unique(np.concatenate([np.arange(0, len(trades), max(1, len(trades) // points)), [len(trades) - 1]]))
    return dict(ts=[int(x) for x in trades["entry_ts"].to_numpy()[keep]], cum_pct=[round(float(x), 2) for x in cum[keep]])


def stop_trades(pred, cut):
    """Model-gated stop entries, one position at a time, as a trade list."""
    sel = pred[pred["p_gbt"] >= cut].sort_values("ts")
    rows, free_at = [], -1
    for ts, exit_ts, d, g, bars in zip(sel.ts, sel.exit_ts, sel["dir"], sel.gross_ret, sel.bars_held):
        if ts < free_at:
            continue
        rows.append((ts, d, g, bars))
        free_at = exit_ts
    return pd.DataFrame(rows, columns=["entry_ts", "dir", "gross_ret", "bars"])


def policies(pred, raw_glob):
    """Trading policies on the validation and test years (see analysis/policy.py)."""
    base = regularize(read_raw(raw_glob))
    mkt = Market.from_frame(base)
    trend, stop = pred["trend"], pred["stop"]
    by_bar = candidates_by_bar(mkt, trend.rename(columns={"p_gbt": "p"}))
    val_p = trend.loc[trend.split == "val", "p_gbt"]
    val_stop = stop.loc[stop.split == "val", "p_gbt"]
    cut = {k: float(np.quantile(val_p, 1 - k)) for k in (0.5, 0.25, 0.10, 0.05, 0.02)}
    cut_stop = {k: float(np.quantile(val_stop, 1 - k)) for k in (0.10, 0.05, 0.02)}
    bounds = {"val": (int(trend[trend.split == "val"].ts.min()), int(trend[trend.split == "test"].ts.min())),
              "test": (int(trend[trend.split == "test"].ts.min()), int(base["ts"].iloc[-1]))}
    grid = [("Rule: every fast break and pullback thrust", "rule", {}),
            ("Model picks the entry: top 10% of scores", "model", dict(p_in=cut[0.10])),
            ("Model picks the entry: top 5%", "model", dict(p_in=cut[0.05])),
            ("Model picks the entry: top 2%", "model", dict(p_in=cut[0.02])),
            ("Top 5% entry, leave only on a break the model rates above its median", "hold", dict(p_in=cut[0.05], p_out=cut[0.5])),
            ("Top 5% entry, leave only on a break in the model's top quarter", "hold", dict(p_in=cut[0.05], p_out=cut[0.25])),
            ("Top 5% entry, leave only on a break in the model's top 10%", "hold", dict(p_in=cut[0.05], p_out=cut[0.10]))]
    out = {"cuts_trend": {str(k): round(v, 4) for k, v in cut.items()}, "cuts_stop": {str(k): round(v, 4) for k, v in cut_stop.items()},
           "val": [], "test": [], "curves_test": {}}
    for period, (a, b) in bounds.items():
        days = (b - a) / DAY_MS
        for label, pol, kw in grid:
            tr = run(mkt, by_bar, a, b, pol, **kw)
            row = dict(policy=label, entries="bar close", **summarise(tr, FEE_TAKER_RT, days))
            out[period].append(row)
            if period == "test" and pol in ("rule", "model") and kw.get("p_in", 0) in (0, cut[0.05]):
                key = "rule" if pol == "rule" else "model_top5"
                out["curves_test"][key + "_net"] = curve(tr, FEE_TAKER_RT)
                out["curves_test"][key + "_gross"] = curve(tr, 0.0)
        part = stop[stop.split == period]
        for label, c in [("Rule inside the minute: every stop entry", -1.0)] + [
                ("Stop entries, model's top %d%%" % round(100 * k), v) for k, v in cut_stop.items()]:
            tr = stop_trades(part, c)
            out[period].append(dict(policy=label, entries="inside the minute", **summarise(tr, FEE_TAKER_RT, days)))
            if period == "test" and c in (-1.0, cut_stop[0.05]):
                key = "stop_all" if c < 0 else "stop_top5"
                out["curves_test"][key + "_net"] = curve(tr, FEE_TAKER_RT)
                out["curves_test"][key + "_gross"] = curve(tr, 0.0)
    return out, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--modes", default="stop,trend")
    args = ap.parse_args()
    summary = {"fees": {"taker_round_trip_bps": 1e4 * FEE_TAKER_RT, "maker_round_trip_bps": 1e4 * FEE_MAKER_RT},
               "label": "result of the rule trade above %.0f bps (the taker fee for a round trip)" % (1e4 * FEE_TAKER_RT),
               "split": {"train": "2020-01 to 2024-12", "val": "2025", "test": "2026-01 to 2026-12-08"}, "modes": {}}
    pred, live = {}, {"modes": {}}
    for mode in args.modes.split(","):
        pred[mode], res = evaluate_mode(args.results, mode)
        summary["modes"][mode] = res
        val = pred[mode][pred[mode].split == "val"]
        live["modes"][mode] = dict(model="gbt", threshold=round(float(np.quantile(val["p_gbt"], 0.9)), 5),
                                   rule="top 10% of validation-year probabilities",
                                   base_rate=res["events"]["val"]["positive_rate"], auc_test=res["models"]["p_gbt"]["auc"]["test"])
    summary["policies"], base = policies(pred, args.raw)
    summary["data"] = dict(candles=int((base["filled"] == 0).sum()), first=str(pd.to_datetime(base["ts"].iloc[0], unit="ms")),
                           last=str(pd.to_datetime(base["ts"].iloc[-1], unit="ms")), missing_minutes=int(base["filled"].sum()))
    for name in ("intuition", "exits", "timeframes", "direction", "seconds", "seconds_strategy", "barriers", "seconds_model",
                 "seconds_model_short", "seconds_cues", "seconds_exits", "seconds_5y_model", "seconds_5y_model_short",
                 "seconds_5y_cues", "seconds_5y_exits", "seconds_5y_seq", "seconds_5y_info", "reversal", "reversal_model",
                 "reversal_grid", "reversal_flow", "reversal_assets", "reversal_risk", "reversal_trend", "playbook", "playbook_model",
                 "playbook_all", "playbook_btc_ticks", "playbook_others_to_btc", "playbook_live", "playbook_new", "playbook_wide", "playbook_wide_first_run", "portfolio_wide"):
        path = os.path.join(args.results, name + ".json")
        if os.path.exists(path):
            summary[name] = json.load(open(path))
    summary.get("reversal_grid", {}).pop("all", None)      # the full grid stays in its own file
    summary.get("playbook", {}).pop("by_side", None)       # long and short apart stay in their own file
    gpt = os.path.join(args.results, "candle_gpt", "candle_gpt.json")
    if os.path.exists(gpt):
        summary["candle_gpt"] = json.load(open(gpt))
    with open(os.path.join(args.results, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(args.results, "live.json"), "w") as fh:
        json.dump(live, fh, indent=1)

    for mode, res in summary["modes"].items():
        print("==", mode, res["events"])
        for col, m in res["models"].items():
            top = m["slices_test"][4]
            print("  %-34s AUC val %.4f test %.4f | top 5%%: n=%s gross %+.2f bps, win after fee %.3f" % (
                m["name"], m["auc"]["val"], m["auc"]["test"], top["trades"], top["gross_bps"], top["win_net_taker"]))
    print("== policies on the test year (taker fee)")
    for r in summary["policies"]["test"]:
        print("  %-72s %-17s trades %6d  win %.3f  gross %+6.2f  net %+7.2f bps  total %+8.0f%%" % (
            r["policy"], r["entries"], r["trades"], r["win_net"], r["gross_bps"], r["net_bps"], r["total_net_pct"]))
    print(json.dumps(live))


if __name__ == "__main__":
    main()
