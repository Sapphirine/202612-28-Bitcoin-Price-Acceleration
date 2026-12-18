"""The trader's actual process, tested on 1-second candles.

The discretionary process has three parts, and the 1-minute tests cover only the last one:

entry          a thrust inside the minute: price moves K x ATR within W seconds. A thrust that carries price
               across the 20-minute average is a "break"; one that starts on the trend side is a "continuation".
danger period  for the first D seconds the trade is judged on seconds alone and is cut as soon as the thrust
               fails (a fixed loss, a trailing loss or a retrace of the thrust itself).
trend exit     a trade that survives the danger period is handed to the 1-minute rule: leave when a
               1-minute close crosses back through the MA20.

Every combination of entry and danger-period rule is simulated with one position at a time, a one-second
reaction delay on both sides (three seconds as a sensitivity) and the taker fee on both sides. The rules
are ranked on the first two thirds of the days and reported on the last third.

    python -m analysis.seconds_strategy --raw 'data/raw_1s/*.csv.gz' --out results/seconds_strategy.json
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd

from analysis.seconds import load_seconds, to_minutes

FEE_TAKER_RT = 10.0      # bps, market orders in and out
FEE_MAKER_RT = 4.0       # bps, resting orders in and out (the floor)
MAX_HOLD_MIN = 240


class Tape:
    """Second and minute arrays with what a trader sees at every second."""

    def __init__(self, sec):
        self.ts = sec["ts"].to_numpy()
        self.o, self.h, self.l, self.c = (sec[k].to_numpy() for k in ("open", "high", "low", "close"))
        mins = to_minutes(sec)
        self.min_ts = mins["ts"].to_numpy()
        mc, mh, ml = mins["close"], mins["high"], mins["low"]
        prev = mc.shift(1)
        tr = pd.concat([mh - ml, (mh - prev).abs(), (ml - prev).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().to_numpy()
        ma20 = mc.rolling(20).mean().to_numpy()
        side = np.sign(mc.to_numpy() - ma20)
        side = pd.Series(side).replace(0.0, np.nan).ffill().fillna(0.0).to_numpy()
        self.min_side = side
        run = np.ones(len(side), dtype=np.int64)              # finished minutes spent on the current side
        for m in range(1, len(side)):
            run[m] = run[m - 1] + 1 if side[m] == side[m - 1] else 1
        # first minute index >= m whose close is below (above) the MA20: where a long (short) is handed its exit
        n = len(side)
        nxt = {1: np.full(n + 1, n, dtype=np.int64), -1: np.full(n + 1, n, dtype=np.int64)}
        for m in range(n - 1, -1, -1):
            for s in (1, -1):
                nxt[s][m] = m if side[m] == -s else nxt[s][m + 1]
        self.next_break = nxt
        # values of the last finished minute, at every second
        m_of = ((self.ts - self.min_ts[0]) // 60_000).astype(np.int64)
        self.valid = (m_of >= 1) & (m_of < n)
        m_of = np.clip(m_of, 1, n - 1)
        self.m_of = m_of
        self.atr = atr[m_of - 1]                         # ATR(14) of finished minutes
        self.side_prev = side[m_of - 1]                  # side of the last finished close
        self.run_prev = run[m_of - 1]                    # and how many minutes it has held
        csum = np.concatenate([[0.0], np.cumsum(self.c)])
        self.sma = {}                                    # short averages of 1-second closes: the "seconds trend"
        for span in (15, 30, 60):
            avg = np.full(len(self.c), np.nan)
            avg[span - 1:] = (csum[span:] - csum[:-span]) / span
            self.sma[span] = avg
        sum19 = mc.rolling(19).sum().to_numpy()
        self.ma_live = (sum19[m_of - 1] + self.c) / 20.0  # the MA20 as the chart draws it, with the forming candle
        self.days = (self.ts[-1] - self.ts[0]) / 86.4e6


def thrusts(tape, w, k):
    """Seconds at which a move of k ATR within w seconds first shows, with direction and context."""
    c = tape.c
    move = np.full(len(c), np.nan)
    move[w:] = (c[w:] - c[:-w]) / tape.atr[w:]
    ok = tape.valid & np.isfinite(move) & (tape.atr > 0)
    rows = []
    for s in (1, -1):
        hit = ok & (s * move >= k)
        recent = pd.Series(hit).rolling(w).max().shift(1).fillna(0).to_numpy().astype(bool)
        idx = np.flatnonzero(hit & ~recent)
        rows.append(pd.DataFrame({"tau": idx, "dir": s}))
    out = pd.concat(rows).sort_values("tau").reset_index(drop=True)
    out = out[(out["tau"] > 3600) & (out["tau"] < len(c) - (MAX_HOLD_MIN + 5) * 60)].reset_index(drop=True)
    tau, s = out["tau"].to_numpy(), out["dir"].to_numpy()
    beyond = s * (c[tau] - tape.ma_live[tau]) > 0
    out["kind"] = np.where(beyond & (tape.side_prev[tau] == -s), "break",
                           np.where(beyond & (tape.side_prev[tau] == s), "continuation", "other"))
    out["burst"] = np.abs(c[tau] - c[tau - w])
    out["prior_run"] = tape.run_prev[tau]
    return out


def simulate(tape, cand, rule, danger, delay=1):
    """Exit of every candidate entry under a danger-period rule; returns per-trade arrays."""
    o, c = tape.o, tape.c
    tau, s = cand["tau"].to_numpy(), cand["dir"].to_numpy().astype(float)
    e = tau + delay                                          # the second in which the entry order fills, at its open
    entry = o[e]
    a = tape.atr[tau]
    n = len(cand)
    exit_idx = np.full(n, -1, dtype=np.int64)
    phase = np.zeros(n, dtype=np.int8)                        # 1 = cut in the danger period, 2 = trend exit
    if danger > 0 and rule is not None:
        win = e[:, None] + np.arange(danger)[None, :]
        pnl = s[:, None] * (c[win] - entry[:, None]) / a[:, None]
        kind, x = rule
        if kind == "loss":                                    # a fixed loss of x ATR
            cut = pnl <= -x
        elif kind == "trail":                                 # x ATR off the best close since the entry
            cut = pnl - np.maximum.accumulate(np.maximum(pnl, 0.0), axis=1) <= -x
        elif kind == "sma":                                   # price falls back through its x-second average
            cut = s[:, None] * (c[win] - tape.sma[int(x)][win]) < 0
        else:                                                 # the thrust itself is given back by the share x
            cut = pnl <= -x * (cand["burst"].to_numpy() / a)[:, None]
        hit = cut.any(axis=1)
        first = cut.argmax(axis=1)
        exit_idx[hit] = e[hit] + first[hit] + delay
        phase[hit] = 1
    rest = exit_idx < 0
    start = e[rest] + danger
    m0 = tape.m_of[start]
    m_exit = np.empty(len(start), dtype=np.int64)
    for sign in (1, -1):
        k = s[rest] == sign
        m_exit[k] = tape.next_break[sign][m0[k]]
    m_exit = np.minimum(m_exit, tape.m_of[e[rest]] + MAX_HOLD_MIN)
    m_exit = np.minimum(m_exit, len(tape.min_ts) - 2)
    idx2 = ((tape.min_ts[m_exit] + 60_000 - tape.ts[0]) // 1000).astype(np.int64) + (delay - 1)
    exit_idx[rest] = np.minimum(idx2, len(o) - 1)
    phase[rest] = 2
    gross = 1e4 * s * (o[exit_idx] / entry - 1.0)
    return e, exit_idx, phase, gross


def one_at_a_time(tau, exit_idx):
    keep = np.zeros(len(tau), dtype=bool)
    free = -1
    for i in range(len(tau)):
        if tau[i] > free:
            keep[i] = True
            free = exit_idx[i]
    return keep


def stats(gross, phase, hold_s, days):
    n = len(gross)
    if n < 30:
        return None
    net = gross - FEE_TAKER_RT
    win, loss = gross[gross > 0], gross[gross <= 0]
    eq = np.cumsum(net)
    dd = float((np.maximum.accumulate(np.concatenate([[0.0], eq])) - np.concatenate([[0.0], eq])).max())
    cut, ran = phase == 1, phase == 2
    return dict(trades=int(n), per_day=round(n / days, 1), win_gross=round(float((gross > 0).mean()), 4),
                win_net=round(float((net > 0).mean()), 4),
                avg_win_bps=round(float(win.mean()), 2) if len(win) else None,
                avg_loss_bps=round(float(loss.mean()), 2) if len(loss) else None,
                gross_bps=round(float(gross.mean()), 3), net_bps=round(float(net.mean()), 3),
                net_bps_maker=round(float(gross.mean() - FEE_MAKER_RT), 3),
                t_gross=round(float(gross.mean() / (gross.std(ddof=1) / np.sqrt(n))), 2),
                total_net_bps=round(float(net.sum()), 0), max_drawdown_bps=round(dd, 0),
                share_cut=round(float(cut.mean()), 4),
                cut_gross_bps=round(float(gross[cut].mean()), 2) if cut.any() else None,
                survivor_gross_bps=round(float(gross[ran].mean()), 2) if ran.any() else None,
                median_hold_s=float(np.median(hold_s)))


def describe(cfg):
    w, k, kind, rule, danger = cfg
    entry = "%s: %.1f ATR within %d s" % ({"all": "any thrust", "break": "thrust through the MA20",
                                              "break10": "thrust through the MA20 after 10+ min on the other side",
                                              "continuation": "thrust on the trend side"}[kind], k, w)
    if rule is None or danger == 0:
        return entry, "no danger period: 1-minute MA20 exit only"
    name = {"loss": "a loss of %.2g ATR", "trail": "%.2g ATR off the best close", "retrace": "%d%% of the thrust given back",
            "sma": "a close through the %d-second average"}[rule[0]]
    x = 100 * rule[1] if rule[0] == "retrace" else rule[1]
    return entry, "first %d s: cut on %s; then 1-minute MA20 exit" % (danger, name % x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sec, n_files, missing = load_seconds(args.raw)
    tape = Tape(sec)
    del sec
    split = int(len(tape.c) * 2 / 3)
    days_all, days_tr, days_te = tape.days, tape.days * 2 / 3, tape.days / 3
    entries = list(itertools.product((5, 10, 20), (1.0, 1.5, 2.0, 3.0)))
    rules = [(None, 0)] + [((kind, x), d) for kind, xs in (("loss", (0.25, 0.5, 1.0)), ("trail", (0.5, 1.0)), ("retrace", (0.5, 1.0)),
                                                         ("sma", (15, 30, 60)))
                           for x in xs for d in (30, 60, 180)]
    rows = []
    for w, k in entries:
        cand_all = thrusts(tape, w, k)
        for kind in ("all", "break", "break10", "continuation"):
            if kind == "all":
                cand = cand_all
            elif kind == "break10":
                cand = cand_all[(cand_all["kind"] == "break") & (cand_all["prior_run"] >= 10)].reset_index(drop=True)
            else:
                cand = cand_all[cand_all["kind"] == kind].reset_index(drop=True)
            if len(cand) < 200:
                continue
            for rule, danger in rules:
                e, x_idx, phase, gross = simulate(tape, cand, rule, danger)
                keep = one_at_a_time(cand["tau"].to_numpy(), x_idx)
                e, x_idx, phase, gross = e[keep], x_idx[keep], phase[keep], gross[keep]
                hold = (x_idx - e).astype(float)
                tr, te = e < split, e >= split
                row = dict(cfg=(w, k, kind, rule, danger), entry=describe((w, k, kind, rule, danger))[0],
                           exit=describe((w, k, kind, rule, danger))[1],
                           all=stats(gross, phase, hold, days_all), train=stats(gross[tr], phase[tr], hold[tr], days_tr),
                           test=stats(gross[te], phase[te], hold[te], days_te))
                if row["all"] and row["train"] and row["test"]:
                    rows.append(row)
        print("entries %2d s / %.1f ATR done: %d candidates" % (w, k, len(cand_all)), flush=True)

    # sensitivity of the reference process to a slower hand: three seconds instead of one
    ref_entry, ref_rule = (10, 1.5), (("retrace", 0.5), 60)
    cand = thrusts(tape, *ref_entry)
    slow = {}
    for delay in (1, 3, 5):
        e, x_idx, phase, gross = simulate(tape, cand, ref_rule[0], ref_rule[1], delay=delay)
        keep = one_at_a_time(cand["tau"].to_numpy(), x_idx)
        slow["%d s" % delay] = stats(gross[keep], phase[keep], (x_idx - e)[keep].astype(float), days_all)

    best_train = sorted(rows, key=lambda r: -r["train"]["net_bps"])[:10]
    net_all = np.array([r["all"]["net_bps"] for r in rows])
    gross_all = np.array([r["all"]["gross_bps"] for r in rows])
    out = {"data": dict(days=round(days_all, 1), seconds=int(len(tape.c)), missing_seconds=missing,
                        first=str(pd.to_datetime(tape.ts[0], unit="ms")), last=str(pd.to_datetime(tape.ts[-1], unit="ms"))),
           "grid": dict(configurations=len(rows), with_positive_gross=int((gross_all > 0).sum()),
                        with_positive_net_taker=int((net_all > 0).sum()),
                        with_positive_net_maker=int((gross_all > FEE_MAKER_RT).sum()),
                        best_gross_bps=round(float(gross_all.max()), 2), median_gross_bps=round(float(np.median(gross_all)), 2)),
           "best_on_train": [dict(entry=r["entry"], exit=r["exit"], train=r["train"], test=r["test"]) for r in best_train],
           "reaction_delay": slow,
           "rows": [dict(entry=r["entry"], exit=r["exit"], window_s=r["cfg"][0], size_atr=r["cfg"][1], kind=r["cfg"][2],
                         rule=None if r["cfg"][3] is None else list(r["cfg"][3]), danger_s=r["cfg"][4], all=r["all"],
                         train=r["train"], test=r["test"]) for r in rows]}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(out["data"])
    print(out["grid"])
    print("best ten on the first two thirds of the days, and how they did on the last third:")
    for r in best_train:
        print("  %-42s | %-62s | train %+6.2f net (%5d trades, win %.0f%%) | test gross %+6.2f net %+6.2f (%d trades, win %.0f%%)" % (
            r["entry"], r["exit"], r["train"]["net_bps"], r["train"]["trades"], 100 * r["train"]["win_net"],
            r["test"]["gross_bps"], r["test"]["net_bps"], r["test"]["trades"], 100 * r["test"]["win_net"]))
    print("reaction delay:", {k: (v["gross_bps"], v["net_bps"]) for k, v in slow.items() if v})


if __name__ == "__main__":
    main()
