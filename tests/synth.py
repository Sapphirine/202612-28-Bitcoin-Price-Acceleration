"""Synthetic 1-minute candles for tests: a random walk with volatility regimes and bursts."""
import numpy as np
import pandas as pd

from btcx.config import MINUTE_MS


def make_candles(n=20_000, seed=7, start_ts=1_600_000_020_000, drop=()):
    rng = np.random.default_rng(seed)
    vol = 0.0004 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    vol = np.clip(vol, 0.0001, 0.003)
    drift = np.zeros(n)
    for start in rng.integers(100, n - 100, size=n // 400):       # momentum bursts
        length = int(rng.integers(5, 40))
        drift[start:start + length] += rng.choice([-1, 1]) * vol[start] * rng.uniform(0.3, 1.2)
    r = rng.normal(0, 1, n) * vol + drift
    close = 30_000 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[close[0]], close[:-1]])
    wick = np.abs(rng.normal(0, 1, (2, n))) * vol * close * 0.6
    high = np.maximum(open_, close) + wick[0]
    low = np.minimum(open_, close) - wick[1]
    volq = np.exp(rng.normal(12, 0.6, n)) * (1 + 40 * np.abs(r) / vol.mean())
    df = pd.DataFrame({
        "ts": start_ts + MINUTE_MS * np.arange(n, dtype="int64"),
        "open": open_, "high": high, "low": low, "close": close,
        "vol": volq / close * 100, "vol_ccy": volq / close, "vol_quote": volq,
    })
    if len(drop):
        df = df.drop(index=list(drop)).reset_index(drop=True)
    return df
