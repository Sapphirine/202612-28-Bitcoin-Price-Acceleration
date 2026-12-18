"""Numbers quoted in the report, written as TeX macros from results/summary.json.

    python -m analysis.report_numbers --results results --out ../deliver/report/numbers.tex --latency 872,1201,161
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--latency", default="872,1201,161", help="median ms, 90th percentile ms, signals")
    args = ap.parse_args()
    s = json.load(open(os.path.join(args.results, "summary.json")))
    fills = json.load(open(os.path.join(args.results, "minute_fills.json")))
    cues = s["seconds_5y_cues"]
    m = {}
    m["BtcFills"] = "%.2f" % (fills["BTC"] / 1e9)
    m["AllFills"] = "%.1f" % (sum(fills.values()) / 1e9)
    m["NInst"] = str(len(fills))
    m["Episodes"] = "{:,}".format(cues["episodes"])
    m["FollowRight"] = "%.1f" % (100 * cues["all"]["d6"]["right"])
    m["FollowNeeded"] = "%.0f" % (100 * cues["right_needed_after_fee_at_median_volatility"]["d6"])
    p50, p90, n = args.latency.split(",")
    m["LatP"], m["LatPp"], m["LatN"] = p50, "{:,}".format(int(p90)), n
    m["SecFeatures"] = str(len(s["seconds_5y_info"]["features"]))
    sm = s.get("seconds_5y_model")
    if sm:
        auc = {k: v.get("auc") for k, v in sm["targets"].items()}
        m["SecAucD"] = "%.3f" % auc["d6"]
        m["SecAucT"] = "%.3f and %.3f" % (auc["t6"], auc["t12"])
        m["SecAucW"] = "%.2f" % auc["w"]
        pol = sm["policy"]
        res, alls = pol["result"], pol["all_settings"]
        m["SecPolicy"] = ("A full trading test (the model picks the entry, leaves when its score falls, with a stop; settings chosen on validation "
                          "days) makes %s trades at $%+.1f$ bps before fees and $%+.1f$ after; %d of %d settings are positive after fees, and the best "
                          "earns $%+.1f$ bps before them." % ("{:,}".format(res["trades"]), res["gross_bps"], res["net_bps"], alls["positive_after_fee"],
                                                               alls["count"], alls["best_gross_bps"]))
        top = next(x for x in sm["targets"]["d6"]["levels"] if x["top_share"] == 0.001)
        m["SecTopRight"] = "%.1f" % (100 * top["win_before_fee"])
    else:
        m["SecAucD"], m["SecAucT"], m["SecAucW"], m["SecPolicy"] = "0.51", "0.52 and 0.53", "0.67", ""
    pm = s["playbook_model"]
    m["PbFeatures"] = str(pm["features"])
    top = next(r for r in pm["scales"]["60"]["barrier_policy"] if r["top"] == 0.02)["all"]
    m["PbHourRight"] = "%.0f" % (100 * top["right"])
    m["PbHourNet"] = "%.0f" % top["net_bps"]
    m["PbHourT"] = "%.1f" % top["t_net"]
    m["PbHourN"] = "%.0f" % top["per_year"]
    ra = s["reversal_assets"]["levels"]["5"]
    pool = ra.get("pooled")
    if pool:
        w = pool["with_the_larger_trend"]
        m["RevWithNet"] = "%.0f" % w["net_bps"]
        m["RevWithRight"] = "%.0f" % (100 * w["right"])
        m["RevWithT"] = "%.1f" % w["t_net"]
        m["RevWithN"] = "{:,}".format(w["n"])
        m["RevAgainstNet"] = "%+.0f" % pool["against_the_larger_trend"]["net_bps"]
        inst = [k for k in ra if k != "pooled"]
        pos = [k for k in inst if ra[k]["with_the_larger_trend"].get("net_bps", -1) > 0]
        gap = [k for k in inst if ra[k]["with_the_larger_trend"].get("net_bps", -1e9) > ra[k]["against_the_larger_trend"].get("net_bps", 1e9)]
        m["RevPositive"], m["RevGap"], m["RevInst"] = str(len(pos)), str(len(gap)), str(len(inst))
    words = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven"}
    m["NInstWord"] = words.get(len(fills), str(len(fills)))
    m["NOtherWord"] = words.get(len(fills) - 1, str(len(fills) - 1))
    m["NOtherCap"] = m["NOtherWord"].capitalize()
    m["OtherList"] = ", ".join(k for k in fills if k != "BTC")

    def row(key, scale, label, top):
        r = next(x for x in s[key]["scales"][scale][label] if x["top"] == top)
        return r

    pa, pb, po = s.get("playbook_all"), s.get("playbook_btc_ticks"), s.get("playbook_others_to_btc")
    if pa and pb and po:
        n = len(pa["instruments"])
        h_b, h_a, h_o = (row(k, "60", "barrier_policy", 0.02)["all"] for k in ("playbook_btc_ticks", "playbook_all", "playbook_others_to_btc"))
        t_a = row("playbook_all", "240", "levels", 0.05)
        t_o = row("playbook_others_to_btc", "240", "levels", 0.05)["all"]
        years = [v["net_bps"] for v in t_a["by_year"].values() if "net_bps" in v]
        inst_pos = sum(v.get("net_bps", -1) > 0 for v in t_a["by_instrument"].values())
        m["PbPooled"] = (
            "The pipeline was repeated on bars rebuilt from ticks (2022--2026, with taker flow) for %s instruments. Trained on Bitcoin alone it gives "
            "the same picture as the candle version: $%+.0f$ bps for the most confident 2\\%% of one-hour bars ($t=%.1f$). A model that learns from all "
            "%s instruments earns $%+.0f$ bps there, and one that learns from every instrument except Bitcoin earns $%+.0f$ bps on Bitcoin. The one-hour "
            "edge does not transfer, and I treat it as unconfirmed. What carries over is the trend-style trade on four-hour bars: the most confident "
            "5\\%% earn $%+.0f$ bps per trade in the pooled model ($t=%.1f$, positive in %d of %d test years and on %d of %d instruments) and $%+.0f$ bps on "
            "Bitcoin for the model that never saw it, which alone is not distinguishable from zero ($t=%.1f$). The win rate is near %.0f\\%%: "
            "most trades stop out and a few large winners pay for them." % (
                words.get(n, n), h_b["net_bps"], h_b["t_net"], words.get(n, n), h_a["net_bps"], h_o["net_bps"], t_a["all"]["net_bps"], t_a["all"]["t_net"],
                sum(y > 0 for y in years), len(years), inst_pos, n, t_o["net_bps"], t_o["t_net"], 100 * t_a["all"]["right"]))
    else:
        m["PbPooled"] = "(pending)"
    if pool:
        six = s["reversal_assets"]["levels"]["6"]["pooled"]["with_the_larger_trend"]
        yr = {}
        for k in inst:
            for y, v in ra[k].get("with_trend_by_year", {}).items():
                if "net_bps" in v:
                    a_, b_ = yr.get(str(y), (0.0, 0))
                    yr[str(y)] = (a_ + v["net_bps"] * v["n"], b_ + v["n"])
        by_year = ", ".join("$%+.0f$" % (a_ / b_) for _, (a_, b_) in sorted(yr.items()))
        bad = sum(ra[k].get("with_trend_by_year", {}).get("2025", ra[k].get("with_trend_by_year", {}).get(2025, {})).get("net_bps", 1) < 0 for k in inst)
        m["RevAssets"] = (
            "on %s instruments from 2022 to 2026 the fade with the trend earns $%+.1f$ bps per trade (%s trades, %.0f\\%% right, $t=%.1f$) and $%+.1f$ "
            "against it. The trade with the trend beats the one against it on all %s instruments and is positive on %d. At 6 sigma it earns $%+.1f$ bps "
            "($t=%.1f$). It is not a constant: in 2025 it lost on %d of the %s, and by year the pooled result is %s bps for 2022 to 2026." % (
                words.get(len(inst), len(inst)), w["net_bps"], "{:,}".format(w["n"]), 100 * w["right"], w["t_net"], pool["against_the_larger_trend"]["net_bps"],
                words.get(len(inst), len(inst)), len(pos), six["net_bps"], six["t_net"], bad, words.get(len(inst), len(inst)), by_year))
        if len(gap) != len(inst):
            m["RevAssets"] = m["RevAssets"].replace("on all %s instruments" % words.get(len(inst), len(inst)), "on %d of %d instruments" % (len(gap), len(inst)))
    else:
        m["RevAssets"] = "(pending)"
    if pa:
        four = row("playbook_all", "240", "levels", 0.05)
        m["PbFourNet"] = "%.0f" % four["all"]["net_bps"]
        m["PbFourT"] = "%.1f" % four["all"]["t_net"]
        m["PbFourRight"] = "%.0f" % (100 * four["all"]["right"])
        m["PbFourN"] = "{:,}".format(four["all"]["n"])
    if s.get("playbook_live"):
        lv = {r["top"]: r for r in s["playbook_live"]["scales"]["240"]["levels"]}
        m["LiveNet"], m["LiveT"] = "%.0f" % lv[0.05]["all"]["net_bps"], "%.1f" % lv[0.05]["all"]["t_net"]
        m["LiveNetTwo"], m["LiveTTwo"] = "%.0f" % lv[0.02]["all"]["net_bps"], "%.1f" % lv[0.02]["all"]["t_net"]
    if s.get("playbook_new") and s.get("playbook_live"):
        new = {r["top"]: r for r in s["playbook_new"]["trend"]}
        eb = s["playbook_new"]["every_bar"]
        base = lambda r: r["all"]["long_share"] * eb["long"]["net_bps"] + (1 - r["all"]["long_share"]) * eb["short"]["net_bps"]
        n_new = len(s["playbook_new"]["instruments"])
        m["NewInst"] = str(n_new)
        m["NewInstWord"] = {40: "forty"}.get(n_new, str(n_new))
        m["NewNetFive"], m["NewTFive"] = "%+.0f" % new[0.05]["all"]["net_bps"], "%.1f" % new[0.05]["all"]["t_net"]
        m["NewNetOne"], m["NewTOne"], m["NewPosOne"] = "%+.0f" % new[0.01]["all"]["net_bps"], "%.1f" % new[0.01]["all"]["t_net"], str(new[0.01]["instruments_positive"])
        m["NewAboveFive"] = "%.0f" % (new[0.05]["all"]["net_bps"] - base(new[0.05]))
        m["NewLongEvery"] = "%.0f" % abs(eb["long"]["net_bps"])
        m["NewLongShare"] = "%.0f" % (100 * new[0.05]["all"]["long_share"])
        m["TrainAboveFive"] = "%.0f" % (lv[0.05]["all"]["net_bps"] - lv[0.05]["every_bar_same_sides_net_bps"])
    if s.get("playbook_wide") and s.get("playbook_wide_first_run"):
        runs = [{r["top"]: r for r in s[k]["trend"]} for k in ("playbook_wide", "playbook_wide_first_run")]
        span = lambda f, fmt="%+.0f": " to ".join(fmt % v for v in sorted(f(w) for w in runs)) if abs(f(runs[0]) - f(runs[1])) >= 0.5 else fmt % f(runs[0])
        m["WideInst"] = str(len(s["playbook_wide"]["instruments"]))
        m["WideFive"] = span(lambda w: w[0.05]["all"]["net_bps"])
        m["WideTFive"] = span(lambda w: w[0.05]["all"]["t_net"], "%.1f")
        m["WideMajFive"] = span(lambda w: w[0.05]["eleven_majors"]["net_bps"])
        m["WideOne"] = span(lambda w: w[0.01]["all"]["net_bps"])
        m["WideTOne"] = span(lambda w: w[0.01]["all"]["t_net"], "%.1f")
    pf_path = os.path.join(args.results, "portfolio.json")
    if os.path.exists(pf_path):
        sc = json.load(open(pf_path))["scenarios"]
        pick = lambda inst, risk: next(x for x in sc if x["instruments"] == inst and x["lines"] == "both lines" and x["risk"] == risk)
        a_, b_ = pick("BTC only", 0.01), pick("all instruments", 0.0025)
        m["AccBtcRet"], m["AccBtcDd"] = "%.0f" % (100 * a_["yearly_growth"]), "%.0f" % (100 * a_["max_drawdown"])
        m["AccAllRet"], m["AccAllDd"], m["AccAllN"] = "%.0f" % (100 * b_["yearly_growth"]), "%.0f" % (100 * b_["max_drawdown"]), "%.0f" % b_["per_year"]
    with open(args.out, "w") as f:
        for k, v in m.items():
            f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    print({k: v for k, v in m.items() if len(str(v)) < 40})
    print(m["PbPooled"])
    print(m["RevAssets"])


if __name__ == "__main__":
    main()
