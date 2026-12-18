"""The trader's working beliefs about the rule, each checked against seven years of events.

For every belief the rule's entries are split into buckets and the mean result per trade (before fees) is
reported with its t-statistic. No model is involved.

    python -m analysis.intuition --events results/local --out results/intuition.json
"""
import argparse
import json

import numpy as np
import pandas as pd

from analysis.lab import LABEL_RET, load

SETS = {
    "stop_A": ("stop", "A", "Fast break, entered inside the minute"),
    "stop_B": ("stop", "B", "Pullback thrust, entered inside the minute"),
    "close_A": ("trend", "A", "Fast break, entered at the next open"),
    "close_B": ("trend", "B", "Pullback thrust, entered at the next open"),
}


def table(ev, key):
    rows = []
    for name, g in ev.groupby(key, observed=True)["gross_ret"]:
        n = len(g)
        rows.append(dict(bucket=str(name), n=int(n), gross_bps=round(1e4 * g.mean(), 3),
                         t=round(float(g.mean() / (g.std(ddof=1) / np.sqrt(n))), 2) if n > 2 else None,
                         win_gross=round(float((g > 0).mean()), 4), win_net=round(float((g > LABEL_RET).mean()), 4)))
    return rows


def beliefs(ev, etype):
    out = {}
    prior = np.expm1(ev["f_prior_run"].astype(float)).round()
    if etype == "A":
        out["Length of the trend that was broken (bars)"] = table(
            ev, pd.cut(prior, [4, 9, 19, 39, 79, 10**6], labels=["5-9", "10-19", "20-39", "40-79", "80+"]))
    else:
        wave = ev["f_wave"].clip(upper=4).astype(int).map({1: "1st", 2: "2nd", 3: "3rd", 4: "4th or later"})
        out["Which wave of the run"] = table(ev, pd.Categorical(wave, ["1st", "2nd", "3rd", "4th or later"]))
    s4, s24 = np.sign(ev["f_slope_ma240"].astype(float)), np.sign(ev["f_slope_ma1440"].astype(float))
    align = np.where((s4 > 0) & (s24 > 0), "with both", np.where((s4 < 0) & (s24 < 0), "against both", "mixed"))
    out["4-hour and 24-hour trend"] = table(ev, pd.Categorical(align, ["against both", "mixed", "with both"]))
    out["How directional the last 4 hours were"] = table(
        ev, pd.qcut(ev["f_er240"].astype(float), 3, labels=["choppy", "middle", "trending"]))
    out["Volatility (ATR as a share of price)"] = table(
        ev, pd.qcut(ev["f_natr_bps"].astype(float), 5, labels=["lowest fifth", "2nd", "3rd", "4th", "highest fifth"]))
    out["Volume of the signal bar against the last 20"] = table(
        ev, pd.qcut(ev["f_relvol1"].astype(float), 3, labels=["low", "middle", "spike"]))
    hour = pd.to_datetime(ev["ts"], unit="ms").dt.hour
    out["Session (UTC)"] = table(ev, pd.cut(hour, [-1, 7, 12, 20, 23], labels=["00-08 Asia", "08-13 Europe", "13-21 US", "21-24"]))
    prev = ev["f_prev_ret"].astype(float)
    out["Result of the previous signal"] = table(
        ev[prev != 0], np.where(prev[prev != 0] > 0, "previous signal won", "previous signal lost"))
    out["Year"] = table(ev, pd.to_datetime(ev["ts"], unit="ms").dt.year)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = {m: load("%s/events_%s.parquet" % (args.events, m)) for m in ("stop", "trend")}
    out = {}
    for key, (mode, etype, title) in SETS.items():
        ev = data[mode][data[mode]["etype"] == etype]
        g = ev["gross_ret"]
        out[key] = dict(title=title, n=int(len(ev)), gross_bps=round(1e4 * g.mean(), 3),
                        t=round(float(g.mean() / (g.std(ddof=1) / np.sqrt(len(g)))), 2), beliefs=beliefs(ev, etype))
        print("%-45s n=%7d  %+.2f bps (t %+.1f)" % (title, len(ev), out[key]["gross_bps"], out[key]["t"]))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
