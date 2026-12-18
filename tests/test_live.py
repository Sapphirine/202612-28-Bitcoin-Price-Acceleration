"""The live engine must emit exactly the events the batch job finds, with the same features."""
import numpy as np
import pandas as pd
import pytest

from btcx.config import MINUTE_MS, PRESETS, RAW_COLUMNS
from btcx.features import FEATURES, build_events
from btcx.live import LiveEngine, signal_id
from tests.synth import make_candles


def replay(raw, start, engine, partials=True):
    """Feed bars start.. to the engine the way the exchange would: partial updates, then the confirmed bar."""
    signals, outcomes = [], []
    for k in range(start, len(raw)):
        bar = raw.iloc[k]
        base = {"inst": "X", "ts": int(bar.ts)}
        steps = []
        if partials:
            o, h, l, c = bar.open, bar.high, bar.low, bar.close
            up_first = c >= o
            first_ext = h if up_first else l
            steps.append(dict(base, open=o, high=o, low=o, close=o, vol=0.0, vol_ccy=0.0, vol_quote=0.0, confirm=0))
            steps.append(dict(base, open=o, high=max(o, first_ext), low=min(o, first_ext), close=first_ext,
                              vol=bar.vol / 2, vol_ccy=bar.vol_ccy / 2, vol_quote=bar.vol_quote / 2, confirm=0))
            steps.append(dict(base, open=o, high=h, low=l, close=c, vol=bar.vol, vol_ccy=bar.vol_ccy,
                              vol_quote=bar.vol_quote, confirm=0))
        steps.append(dict(base, **{col: float(bar[col]) for col in RAW_COLUMNS[1:]}, confirm=1))
        for j, msg in enumerate(steps):
            msg["recv_ms"] = int(bar.ts) + 15_000 * (j + 1)
            s, o_ = engine.update([msg], now_ms=msg["recv_ms"] + 200)
            signals += s
            outcomes += o_
    return signals, outcomes


@pytest.mark.parametrize("partials", [True, False])
def test_live_equals_batch(partials):
    raw = make_candles(4_100, seed=11)
    start = 3_800
    engine = LiveEngine()
    engine.bootstrap("X", raw.iloc[:start])
    signals, outcomes = replay(raw, start, engine, partials)
    assert len(signals) > 8
    got = {s["signal_id"]: s for s in signals}
    assert len(got) == len(signals)                     # nothing reported twice

    first_live_bar = int(raw.ts.iloc[start])
    for mode in ("stop", "trend"):
        ev, _ = build_events(raw, PRESETS[mode])
        # stop events refer to the last finished bar, so the first live fill has ts = first_live_bar - 1 min
        lo = first_live_bar - MINUTE_MS if mode == "stop" else first_live_bar
        hi = int(raw.ts.iloc[-1]) - (MINUTE_MS if mode == "stop" else 0)
        want = ev[(ev.ts >= lo) & (ev.ts <= hi)]
        want_ids = {signal_id("X", mode, r.ts, r.etype, r.dir): r for r in want.itertuples()}
        live_ids = {k for k, v in got.items() if v["mode"] == mode}
        assert live_ids == set(want_ids)
        for sid, row in want_ids.items():
            feats = got[sid]["features"]
            np.testing.assert_allclose([feats[f] for f in FEATURES],
                                       np.nan_to_num([getattr(row, f) for f in FEATURES]), rtol=1e-6, atol=1e-6)
            if mode == "stop":                           # the fill price is the resting order price
                assert got[sid]["entry_px"] == pytest.approx(row.entry_px)
            else:                                        # the next open is not known at signal time
                assert got[sid]["entry_px"] is None
        closed = {o["signal_id"]: o for o in outcomes}
        for sid, row in want_ids.items():
            if sid in closed:
                assert closed[sid]["gross_ret"] == pytest.approx(row.gross_ret)
                assert closed[sid]["exit_ts"] == row.exit_ts
    assert len(outcomes) > 5


def test_stop_signal_fires_before_the_bar_closes():
    raw = make_candles(4_000, seed=11)
    start = 3_800
    engine = LiveEngine()
    engine.bootstrap("X", raw.iloc[:start])
    signals, _ = replay(raw, start, engine, partials=True)
    stop = [s for s in signals if s["mode"] == "stop"]
    early = [s for s in stop if s["exchange_ms"] < s["bar_ts"] + 2 * MINUTE_MS]   # before the fill bar is confirmed
    assert len(early) == len(stop) > 3
