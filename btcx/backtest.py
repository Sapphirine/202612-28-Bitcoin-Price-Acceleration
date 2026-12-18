"""Trade-level evaluation of a set of breakout events.

Each event is one unit trade: enter at the next open after the signal, exit at
the next open after the exit signal. Returns are simple returns on notional
(1x, no leverage) and are summed, not compounded, so numbers stay comparable
across policies with different trade counts.
"""
import numpy as np
import pandas as pd

from .config import DEFAULT

DAY_MS = 86_400_000


def net_returns(ev, fee_per_side):
    return ev["gross_ret"].to_numpy("float64") - 2.0 * fee_per_side


def trade_stats(ev, fee_per_side=DEFAULT.fee_taker, mask=None, label=""):
    """Summary of the trades selected by ``mask`` (all closed trades by default)."""
    closed = ev["closed"].to_numpy() == 1
    sel = closed if mask is None else (closed & np.asarray(mask, dtype=bool))
    sub = ev[sel]
    n = len(sub)
    if n == 0:
        return {"policy": label, "trades": 0}
    gross = sub["gross_ret"].to_numpy("float64")
    net = gross - 2.0 * fee_per_side
    order = np.argsort(sub["ts"].to_numpy())
    curve = np.cumsum(net[order])
    drawdown = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], curve])) - np.concatenate([[0.0], curve])))
    days = max(1.0, (sub["ts"].max() - sub["ts"].min()) / DAY_MS)
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    return {
        "policy": label,
        "trades": int(n),
        "trades_per_day": round(n / days, 2),
        "win_rate": round(float((net > 0).mean()), 4),
        "gross_bps": round(1e4 * float(gross.mean()), 3),
        "net_bps": round(1e4 * float(net.mean()), 3),
        "median_net_bps": round(1e4 * float(np.median(net)), 3),
        "total_net_pct": round(100 * float(net.sum()), 2),
        "profit_factor": round(float(wins / losses), 3) if losses > 0 else float("inf"),
        "t_stat": round(float(net.mean() / (net.std(ddof=1) / np.sqrt(n))), 2) if n > 1 and net.std() > 0 else 0.0,
        "max_drawdown_pct": round(100 * drawdown, 2),
        "avg_bars_held": round(float(sub["bars_held"].mean()), 1),
    }


def equity_curve(ev, fee_per_side=DEFAULT.fee_taker, mask=None, points=400):
    """Cumulative net return over time, down-sampled for plotting."""
    closed = ev["closed"].to_numpy() == 1
    sel = closed if mask is None else (closed & np.asarray(mask, dtype=bool))
    sub = ev[sel].sort_values("ts")
    if sub.empty:
        return pd.DataFrame({"ts": [], "cum_net_pct": []})
    cum = 100 * np.cumsum(sub["gross_ret"].to_numpy("float64") - 2.0 * fee_per_side)
    step = max(1, len(sub) // points)
    keep = np.unique(np.concatenate([np.arange(0, len(sub), step), [len(sub) - 1]]))
    return pd.DataFrame({"ts": sub["ts"].to_numpy()[keep], "cum_net_pct": cum[keep]})


def threshold_table(ev, prob, fee_per_side=DEFAULT.fee_taker, thresholds=None):
    """Trade statistics when only events with probability >= threshold are taken."""
    prob = np.asarray(prob, dtype="float64")
    if thresholds is None:
        thresholds = [0.0] + [round(float(q), 4) for q in np.quantile(prob, [0.5, 0.7, 0.8, 0.9, 0.95, 0.98])]
    rows = []
    for th in thresholds:
        row = trade_stats(ev, fee_per_side, prob >= th, label="p>=%.3f" % th)
        row["threshold"] = th
        rows.append(row)
    return pd.DataFrame(rows)


def pick_threshold(ev, prob, fee_per_side=DEFAULT.fee_taker, min_trades=200):
    """Threshold maximising total net return on a validation set, among cuts keeping >= min_trades."""
    prob = np.asarray(prob, dtype="float64")
    closed = ev["closed"].to_numpy() == 1
    net = ev["gross_ret"].to_numpy("float64") - 2.0 * fee_per_side
    best_th, best_val = 1.01, 0.0          # default: trade nothing if nothing is profitable
    for th in np.unique(np.round(np.quantile(prob[closed], np.linspace(0.0, 0.99, 100)), 5)):
        sel = closed & (prob >= th)
        if sel.sum() < min_trades:
            continue
        val = float(net[sel].sum())
        if val > best_val:
            best_th, best_val = float(th), val
    return best_th
