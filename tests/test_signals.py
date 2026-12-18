"""The live monitor's logic replayed on history must give the trades of the back-tests it comes from."""
import numpy as np
import pandas as pd

from analysis.playbook import BARRIER, CAP, EXITS, barrier, managed
from analysis.reversal_risk import MOVES, fade
from btcx import signals as S
from btcx.setups import unit_of
from tests.synth import make_candles


def research_fade(o, h, l, c, lookback, trend, zmin):
    """The trades of ``analysis.reversal_risk`` with the larger-trend filter, for any look-back."""
    n = len(c)
    z = np.zeros((len(MOVES), n))
    move = np.zeros((len(MOVES), n))
    for a, k in enumerate(MOVES):
        move[a, k:] = c[k:] - c[:-k]
        sd = pd.Series(move[a]).rolling(lookback, min_periods=lookback // 2).std().shift(1).to_numpy()
        z[a] = np.where(np.isfinite(sd) & (sd > 0), move[a] / np.where(sd > 0, sd, 1.0), 0.0)
    big = np.zeros(n)
    big[trend:] = c[trend:] - c[:-trend]
    holds = np.asarray([k // 2 for k in MOVES], dtype=np.int64)
    return fade(o, h, l, c, z, move, holds, zmin, 0.0, 0, 0.0, big > 0, big < 0)


def live_fade(o, h, l, c, lookback, trend, zmin, start):
    book, trades = S.Fade(), []
    need = max(lookback, trend) + max(MOVES) + 1
    for i in range(start, len(c)):
        cand = None
        if book.pos is None and i > book.busy_until:
            levels, tr = S.fade_levels(c[max(0, i + 1 - need):i + 1], lookback, trend)
            cand = S.fade_candidate(levels, tr, zmin)
        for ev in book.step(i, o[i], h[i], l[i], c[i], cand):
            if ev["type"] == "exit":
                trades.append((ev["signal_minute"] + 1, ev["side"], ev["result"], ev["worst"], ev["minute"]))
    return trades


def test_fade_replays_the_backtest():
    raw = make_candles(120_000, seed=11)
    o, h, l, c = (1e4 * np.log(raw[k].to_numpy()) for k in ("open", "high", "low", "close"))
    lookback, trend, zmin = 3_000, 3_000, 2.0
    at, side, res, mae, out, hit = research_fade(o, h, l, c, lookback, trend, zmin)
    first = lookback + max(MOVES) + 1                       # the live book waits for a full look-back
    k0 = int(np.searchsorted(at, first + 1))
    while k0 > 0 and out[k0 - 1] >= first:                  # start where the back-test is flat
        first, k0 = int(out[k0 - 1]) + 1, int(np.searchsorted(at, int(out[k0 - 1]) + 2))
    live = live_fade(o, h, l, c, lookback, trend, zmin, first)
    last = len(c) - max(MOVES) // 2 - 3                     # the back-test stops scanning here
    live = [t for t in live if t[0] - 1 < last]
    want = [(int(a), int(s), float(r), float(m), int(e)) for a, s, r, m, e in zip(at[k0:], side[k0:], res[k0:], mae[k0:], out[k0:])]
    assert len(want) > 20
    assert [(t[0], t[1], t[4]) for t in live] == [(t[0], t[1], t[4]) for t in want]
    assert np.allclose([t[2] for t in live], [t[2] for t in want], atol=1e-6)
    assert np.allclose([t[3] for t in live], [t[3] for t in want], atol=1e-6)


def test_triggers_agree_with_the_rule():
    raw = make_candles(12_000, seed=5)
    c = 1e4 * np.log(raw["close"].to_numpy())
    lookback = trend = 3_000
    for i in range(6_000, 12_000, 97):
        buf = c[:i + 1].copy()
        levels, tr = S.fade_levels(buf, lookback, trend)
        trig = S.fade_triggers(levels, tr, buf[-1])
        if trig["nearest"] is None:
            continue
        k = trig["nearest"]
        buf[-1] = trig["by_move"][k]["level"] - trig["side"] * 1e-6      # just through the nearest level
        levels2, _ = S.fade_levels(buf, lookback, trend)
        cand = S.fade_candidate(levels2, tr)
        assert cand is not None and cand["side"] == trig["side"]
        buf[-1] = trig["by_move"][k]["level"] + trig["side"] * 1e-3      # just short of it: this move does not trigger
        levels3, _ = S.fade_levels(buf, lookback, trend)
        assert abs(levels3[k]["z"]) < S.ZMIN


def bars(n=6_000, seed=3):
    raw = make_candles(n * 20, seed=seed)
    g = raw.groupby(np.arange(len(raw)) // 20)
    b = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    return tuple(1e4 * np.log(b[k].to_numpy()) for k in ("open", "high", "low", "close"))


def test_positions_replay_the_backtest():
    o, h, l, c = bars()
    u = unit_of(c)
    assert (S.STOP_UNITS, S.TRAIL_UNITS) == EXITS["base"] and S.BARRIER_UNITS == BARRIER and S.CAP_BARS == CAP
    for side in ("long", "short"):
        oo, hh, ll, cc = S.mirror(side, o, h, l, c)
        res_m, held_m = managed(oo, hh, ll, cc, u, S.STOP_UNITS, S.TRAIL_UNITS, CAP)
        out_b, res_b, held_b = barrier(oo, hh, ll, cc, u, BARRIER, CAP)
        for i in range(300, len(c) - CAP - 2, 7):
            for cls, res, held in ((S.Trend, res_m, held_m), (S.Target, res_b, held_b)):
                p = cls(oo[i + 1], u[i])
                r, j = None, i
                while r is None:
                    j += 1
                    r = p.update(oo[j], hh[j], ll[j], cc[j])
                assert j - i == held[i], (side, cls.__name__, i)
                assert abs(r - res[i]) < 1e-9
