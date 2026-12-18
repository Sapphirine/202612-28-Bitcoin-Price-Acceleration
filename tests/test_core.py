import numpy as np
import pandas as pd
import pytest

from btcx.backtest import pick_threshold, threshold_table, trade_stats
from btcx.config import DEFAULT, MINUTE_MS, PRESETS
from btcx.features import FEATURES, SEQ_CHANNELS, build_events
from btcx.indicators import add_indicators, regularize
from tests.synth import make_candles


from dataclasses import replace


@pytest.fixture(scope="module", params=["close", "stop", "trend"])
def built(request):
    p = PRESETS[request.param]
    raw = make_candles(20_000)
    ev, df, seq = build_events(raw, p, with_sequences=True)
    return raw, ev, df, seq, p


def test_regularize_fills_gaps():
    raw = make_candles(3_000, drop=range(1000, 1037))
    reg = regularize(raw)
    assert len(reg) == 3_000
    assert reg["filled"].sum() == 37
    assert (np.diff(reg["ts"]) == MINUTE_MS).all()
    gap = reg.iloc[1000:1037]
    assert (gap["open"] == gap["close"]).all() and (gap["vol_quote"] == 0).all()
    assert gap["close"].iloc[0] == reg["close"].iloc[999]


def test_events_basic(built):
    raw, ev, df, seq, p = built
    assert len(ev) > 100
    assert set(ev["etype"]) == ({"A", "B", "X", "H"} if p.all_crosses else {"A", "B"})
    assert set(ev["dir"]) == {-1, 1}
    assert (ev["i"] >= DEFAULT.warmup).all()
    closed = ev[ev["closed"] == 1]
    assert len(closed) > 0.95 * len(ev)
    assert np.isfinite(closed[FEATURES].to_numpy()).all()
    assert seq.shape == (len(ev), DEFAULT.seq_len, len(SEQ_CHANNELS))
    assert np.isfinite(seq).all()


def test_signal_definition(built):
    raw, ev, df, seq, p = built
    c, o, h, l, ma, atr = (df[k].to_numpy() for k in ("close", "open", "high", "low", "ma20", "atr"))
    for row in ev[ev["etype"].isin(["A", "B"])].itertuples():
        t, s = row.i, row.dir
        k = p.k_fast if row.etype == "A" else p.k_thrust
        if p.entry == "close":
            assert np.isnan(row.level)
            assert s * (c[t] - ma[t]) > 0                     # close is on the breakout side
            assert s * (c[t] - o[t]) / atr[t - 1] >= k - 1e-9
            if row.etype == "A":
                assert s * (c[t - 1] - ma[t - 1]) <= 0        # fresh cross
        else:
            f = t + 1                                         # the bar in which the stop is filled
            assert row.level == pytest.approx(o[f] + s * k * atr[t])
            assert (h[f] >= row.level) if s > 0 else (l[f] <= row.level)
            if row.etype == "A":
                assert s * (c[t] - ma[t]) <= 0                # last finished bar still on the old side
                assert s * (row.level - ma[t]) > 0            # the order sits beyond the trend line
            else:
                assert s * (c[t] - ma[t]) >= 0
        if row.etype == "A":
            assert row.prior_run >= p.min_prior


def test_trend_set_covers_every_decision_point():
    """The trend set holds the rule entries unchanged, every other cross, and the checkpoints of each run."""
    raw = make_candles(20_000)
    p = PRESETS["trend"]
    ev, df = build_events(raw, p)
    rule, _ = build_events(raw, PRESETS["close"])
    keys = ["i", "dir", "etype", "wave"]
    same = ev[ev["etype"].isin(["A", "B"])].reset_index(drop=True)
    assert (same[keys].to_numpy() == rule[keys].to_numpy()).all()
    np.testing.assert_allclose(same["gross_ret"].to_numpy(), rule["gross_ret"].to_numpy(), equal_nan=True)

    c, ma = df["close"].to_numpy(), df["ma20"].to_numpy()
    side = pd.Series(np.sign(c - ma)).replace(0.0, np.nan).ffill().to_numpy()   # a close on the line keeps the run
    every = np.flatnonzero(side[1:] != side[:-1]) + 1
    cross = every[every >= p.warmup]
    at_cross = ev[ev["etype"].isin(["A", "X"])]
    assert (at_cross["i"].to_numpy() == cross).all()
    assert (at_cross["dir"].to_numpy() == side[cross]).all()
    assert (at_cross["bars_in_run"] == 1).all()

    hold = ev[ev["etype"] == "H"]
    assert set(hold["bars_in_run"] - 1) <= set(p.ages) and len(hold) > len(at_cross)
    assert (hold["i"] - hold["run_start"] == hold["bars_in_run"] - 1).all()
    assert (side[hold["i"].to_numpy()] == hold["dir"].to_numpy()).all()
    # a checkpoint exists for every age the run reached, unless a pullback entry sits on that bar
    ends = np.append(every[1:], len(c))
    b_bars = set(ev.loc[ev["etype"] == "B", "i"])
    want = {t0 + a for t0, t1 in zip(every, ends) for a in p.ages if p.warmup <= t0 + a < t1} - b_bars
    assert set(hold["i"]) == want


def test_resampled_bars():
    raw = make_candles(40_000)
    p = replace(PRESETS["trend"], bar_min=5)
    ev, df = build_events(raw, p)
    assert (np.diff(df["ts"]) == 5 * MINUTE_MS).all() and (df["ts"] % (5 * MINUTE_MS) == 0).all()
    first = int(np.flatnonzero(raw["ts"].to_numpy() == df["ts"].iloc[10])[0])
    block = raw.iloc[first:first + 5]
    bar = df.iloc[10]
    assert bar["open"] == block["open"].iloc[0] and bar["close"] == block["close"].iloc[-1]
    assert bar["high"] == block["high"].max() and bar["low"] == block["low"].min()
    assert bar["vol_quote"] == pytest.approx(block["vol_quote"].sum())
    assert len(ev) > 200 and np.isfinite(ev.loc[ev["closed"] == 1, FEATURES].to_numpy()).all()


def test_exit_is_first_cross_back(built):
    raw, ev, df, seq, p = built
    c, o, ma = (df[k].to_numpy() for k in ("close", "open", "ma20"))
    for row in ev[ev["closed"] == 1].itertuples():
        t, u, s = row.i, row.exit_i, row.dir
        entry = o[t + 1] if p.entry == "close" else row.level
        assert row.entry_px == entry and row.exit_px == o[u + 1]
        assert u >= t + 1
        assert (s * (c[t + 1:u] - ma[t + 1:u]) >= 0).all()   # stayed on side until the exit signal
        if row.exit_reason == "ma_cross":
            assert s * (c[u] - ma[u]) < 0
        else:
            assert u - t == p.max_hold
        assert row.gross_ret == pytest.approx(s * (o[u + 1] / entry - 1))
        assert row.mfe_atr >= -1e-9 and row.mae_atr <= 1e-9


def test_no_lookahead(built):
    """Features of an event must not change when later candles are removed."""
    raw, ev, df, seq, p = built
    cut = 14_000
    ev2, df2, seq2 = build_events(raw.iloc[:cut], p, with_sequences=True)
    last_i = cut - 1 if p.entry == "close" else cut - 2      # a stop entry also needs its fill bar
    full = ev[ev["i"] <= last_i].reset_index(drop=True)
    assert len(ev2) == len(full)
    assert (ev2["i"].to_numpy() == full["i"].to_numpy()).all()
    known = (full["closed"] == 1) & (full["exit_i"] < cut - 2)
    history = ["f_prev_ret", "f_prev_same_dir"]
    static = [f for f in FEATURES if f not in history]
    np.testing.assert_allclose(ev2[static].to_numpy(), full[static].to_numpy(), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(seq2, seq[: len(ev2)], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ev2.loc[known, "gross_ret"], full.loc[known, "gross_ret"])
    # history features only use events closed before the signal bar, so they agree as well
    np.testing.assert_allclose(ev2[history].to_numpy(), full[history].to_numpy(), rtol=1e-9, atol=1e-9)


def test_chunked_equals_whole(built):
    """Processing a slice with a look-back margin reproduces the events of the full pass."""
    raw, ev, df, seq, p = built
    lo, hi = 9_000, 13_000
    lookback, lookahead = 3_000, p.max_hold + 5
    part, _ = build_events(raw.iloc[lo - lookback:hi + lookahead], p)
    ts_lo, ts_hi = raw["ts"].iloc[lo], raw["ts"].iloc[hi]
    part = part[(part["ts"] >= ts_lo) & (part["ts"] < ts_hi)].reset_index(drop=True)
    whole = ev[(ev["ts"] >= ts_lo) & (ev["ts"] < ts_hi)].reset_index(drop=True)
    assert len(part) == len(whole) > 20
    assert (part["ts"].to_numpy() == whole["ts"].to_numpy()).all()
    np.testing.assert_allclose(part[FEATURES].to_numpy(), whole[FEATURES].to_numpy(), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(part["gross_ret"].to_numpy(), whole["gross_ret"].to_numpy(), rtol=1e-12)


def test_backtest_numbers(built):
    raw, ev, df, seq, p = built
    stats = trade_stats(ev, fee_per_side=0.0005, label="all")
    closed = ev[ev["closed"] == 1]
    net = closed["gross_ret"] - 0.001
    assert stats["trades"] == len(closed)
    assert stats["net_bps"] == pytest.approx(1e4 * net.mean(), abs=1e-3)
    assert stats["total_net_pct"] == pytest.approx(100 * net.sum(), abs=1e-2)
    oracle = (ev["gross_ret"].fillna(0) > 0.001).astype(float).to_numpy()
    table = threshold_table(ev, oracle, thresholds=[0.0, 0.5])
    assert table.loc[1, "win_rate"] == 1.0 and table.loc[1, "trades"] < table.loc[0, "trades"]
    assert pick_threshold(ev, oracle, min_trades=10) > 0.0
