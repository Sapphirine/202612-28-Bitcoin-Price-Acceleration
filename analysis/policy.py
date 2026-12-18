"""Trading policies on top of the model: one position at a time, decisions at the bar close, fills at the next open.

rule      the discretionary rule made mechanical: enter on every fast break (A) and pullback thrust (B),
          leave when the close crosses back through the MA20.
model     enter on the first candidate of a run whose probability is at least ``p_in`` (any candidate type,
          so slow but steady breaks qualify too); same exit.
hold      as ``model``, but a cross back through the MA20 only ends the trade when the model rates the
          opposite move as real (probability at least ``p_out``); otherwise the trade is held through the
          shake-out. A loss of ``stop_atr`` ATR or ``max_hold`` bars ends it regardless.
reverse   as ``hold``, and an opposite candidate with probability at least ``p_in`` flips the position.

The simulator walks the 1-minute bars of a period once per policy and returns the list of trades.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from btcx.config import MINUTE_MS


@dataclass
class Market:
    ts0: int
    open: np.ndarray
    close: np.ndarray
    side: np.ndarray        # +1 / -1: side of the close relative to the MA20 (a close on the line keeps the side)
    atr: np.ndarray

    @classmethod
    def from_frame(cls, base, ma=20, atr_n=14):
        c = base["close"]
        prev = c.shift(1)
        tr = pd.concat([base["high"] - base["low"], (base["high"] - prev).abs(), (base["low"] - prev).abs()], axis=1).max(axis=1)
        side = np.sign(c - c.rolling(ma).mean()).replace(0.0, np.nan).ffill().fillna(0.0)
        return cls(int(base["ts"].iloc[0]), base["open"].to_numpy(), c.to_numpy(), side.to_numpy().astype(np.int8),
                   tr.rolling(atr_n).mean().to_numpy())

    def index(self, ts):
        return ((np.asarray(ts) - self.ts0) // MINUTE_MS).astype(np.int64)


def candidates_by_bar(mkt, cand):
    """Map bar index -> list of (dir, probability, type) for the candidates of that bar."""
    out = {}
    idx = mkt.index(cand["ts"].to_numpy())
    for i, d, p, e in zip(idx, cand["dir"].to_numpy(), cand["p"].to_numpy(), cand["etype"].to_numpy()):
        out.setdefault(int(i), []).append((int(d), float(p), e))
    return out


def run(mkt, by_bar, start_ts, end_ts, policy="rule", p_in=0.0, p_out=0.0, stop_atr=3.0, max_hold=240):
    o, c, side, atr = mkt.open, mkt.close, mkt.side, mkt.atr
    lo, hi = int(mkt.index(start_ts)), int(min(mkt.index(end_ts), len(o) - 2))
    pos, entry_px, entry_t, entry_atr = 0, 0.0, 0, 0.0
    trades = []
    for t in range(lo, hi):
        cands = by_bar.get(t, ())
        flip = 0
        if pos:
            leave = False
            against = side[t] == -pos
            if policy in ("rule", "model"):
                leave = against
            else:
                opp = max((p for d, p, _ in cands if d == -pos), default=-1.0)
                if opp >= p_out and against:
                    leave = True
                elif pos * (c[t] - entry_px) <= -stop_atr * entry_atr or t - entry_t >= max_hold:
                    leave = True
                if policy == "reverse" and opp >= p_in:
                    leave, flip = True, -pos
            if leave:
                px = o[t + 1]
                trades.append((entry_t, t + 1, pos, entry_px, px, pos * (px / entry_px - 1.0)))
                pos = 0
        if not pos:
            want = flip
            if not want:
                for d, p, e in cands:
                    if d != side[t]:
                        continue
                    if (policy == "rule" and e in ("A", "B")) or (policy != "rule" and p >= p_in):
                        want = d
                        break
            if want:
                pos, entry_px, entry_t, entry_atr = want, o[t + 1], t + 1, atr[t]
    cols = ["entry_i", "exit_i", "dir", "entry_px", "exit_px", "gross_ret"]
    out = pd.DataFrame(trades, columns=cols)
    out["entry_ts"] = mkt.ts0 + out["entry_i"] * MINUTE_MS
    out["bars"] = out["exit_i"] - out["entry_i"]
    return out


def summarise(trades, fee_rt, days):
    g = trades["gross_ret"].to_numpy()
    if len(g) == 0:
        return dict(trades=0)
    net = g - fee_rt
    eq = np.cumsum(net)
    dd = float((np.maximum.accumulate(np.concatenate([[0.0], eq])) - np.concatenate([[0.0], eq])).max())
    win, loss = net[net > 0], net[net <= 0]
    return dict(trades=int(len(g)), per_day=len(g) / days, win_net=float((net > 0).mean()), win_gross=float((g > 0).mean()),
                payoff_net=float(-win.mean() / loss.mean()) if len(win) and len(loss) else float("nan"),
                gross_bps=1e4 * g.mean(), net_bps=1e4 * net.mean(), total_gross_pct=100 * g.sum(),
                total_net_pct=100 * net.sum(), max_dd_pct=100 * dd, bars=float(trades["bars"].mean()))
