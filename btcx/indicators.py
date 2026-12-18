"""Causal indicators on a 1-minute candle frame.

Every column at row t uses candles up to and including t only, so the same
code serves the Spark batch job and the streaming job.
"""
import numpy as np
import pandas as pd

from .config import DEFAULT, MINUTE_MS, RAW_COLUMNS

PRICE_COLS = ["open", "high", "low", "close"]
VOL_COLS = ["vol", "vol_ccy", "vol_quote"]


def regularize(df):
    """Return candles on a gap-free 1-minute grid, sorted by time.

    Minutes missing from the exchange feed are filled with a flat candle at the
    previous close and zero volume; the column ``filled`` marks them.
    """
    df = df[RAW_COLUMNS].copy()
    df["ts"] = df["ts"].astype("int64")
    for col in PRICE_COLS + VOL_COLS:
        df[col] = df[col].astype("float64")
    df = df.drop_duplicates("ts", keep="last").sort_values("ts")
    if df.empty:
        return df.assign(filled=np.zeros(0, dtype="int8")).reset_index(drop=True)
    grid = np.arange(df["ts"].iloc[0], df["ts"].iloc[-1] + MINUTE_MS, MINUTE_MS, dtype="int64")
    out = df.set_index("ts").reindex(grid)
    filled = out["close"].isna().to_numpy()
    out["close"] = out["close"].ffill()
    for col in ("open", "high", "low"):
        out[col] = out[col].fillna(out["close"])
    out[VOL_COLS] = out[VOL_COLS].fillna(0.0)
    out["filled"] = filled.astype("int8")
    out.index.name = "ts"
    return out.reset_index()


def resample(df, minutes):
    """Build bars of ``minutes`` minutes from a regular 1-minute frame, aligned to the epoch.

    A bar carries the time stamp of its first minute, like the exchange candles.
    Bars that are not complete (at either end of the frame) are dropped.
    """
    if minutes == 1:
        return df
    step = minutes * MINUTE_MS
    g = df.groupby(df["ts"].to_numpy() // step, sort=True)
    out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                vol=("vol", "sum"), vol_ccy=("vol_ccy", "sum"), vol_quote=("vol_quote", "sum"),
                filled=("filled", "min"), n=("ts", "size"))
    out.insert(0, "ts", out.index.to_numpy().astype("int64") * step)
    return out[out["n"] == minutes].drop(columns="n").reset_index(drop=True)


def _window_mean(x, window):
    """Rolling mean in which every window is summed on its own.

    pandas keeps a running sum, so its result at row t depends (in the last
    float digits) on where the series starts. The MA20 and the ATR feed hard
    comparisons in the event rules, so they are computed window by window:
    the same candles always give bit-identical values, whether a month is
    processed alone, inside the whole history, or from the live buffer.
    """
    values = np.asarray(x, dtype="float64")
    out = np.full(len(values), np.nan)
    if len(values) >= window:
        out[window - 1:] = np.lib.stride_tricks.sliding_window_view(values, window).mean(axis=1)
    return pd.Series(out, index=getattr(x, "index", None))


def _rolling_linfit(y, window):
    """Slope per bar and R^2 of an ordinary least-squares line over a rolling window.

    The slope is a correlation with a zero-sum kernel, so it is independent of
    the price level and of where the series starts.
    """
    values = y.to_numpy("float64")
    kernel = np.arange(window, dtype="float64") - (window - 1) / 2.0     # centred bar positions, oldest first
    var_x = (window ** 2 - 1) / 12.0
    slope = np.full(len(values), np.nan)
    if len(values) >= window:
        slope[window - 1:] = np.convolve(values, kernel[::-1], mode="valid") / (window * var_x)
    slope = pd.Series(slope, index=y.index)
    var_y = y.rolling(window).var(ddof=0)
    r2 = (slope ** 2 * var_x / var_y).where(var_y > 0, 0.0).clip(0.0, 1.0)
    return slope, r2


def add_indicators(df, p=DEFAULT):
    """Add trend, volatility, volume and regime columns to a regularized frame."""
    out = df.copy()
    o, h, l, c = out["open"], out["high"], out["low"], out["close"]
    vq = out["vol_quote"]
    logc = np.log(c)
    out["r1"] = logc.diff()

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr"] = _window_mean(tr, p.atr_n)
    out["atr_day"] = tr.rolling(1440).mean()

    out["ma20"] = _window_mean(c, p.ma)
    for w in (5, 10, 60, 240, 1440):
        out["ma%d" % w] = c.rolling(w).mean()

    for w in (20, 60, 1440):
        out["sig%d" % w] = out["r1"].rolling(w).std(ddof=0)

    out["vq20"] = vq.rolling(20).mean()
    out["vq240"] = vq.rolling(240).mean()
    out["vq1440"] = vq.rolling(1440).mean()

    # Wilder-style RSI on closes
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["rsi14"] = 100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))
    out["rsi14"] = out["rsi14"].fillna(100.0).where(gain.notna())

    above = (c > out["ma20"]).astype("float64").where(out["ma20"].notna())
    cross = above.diff().abs()
    abs_move = c.diff().abs()
    for w in (60, 120, 240):
        out["er%d" % w] = (c - c.shift(w)).abs() / abs_move.rolling(w).sum().replace(0.0, np.nan)
        out["frac_above%d" % w] = above.rolling(w).mean()
        out["ncross%d" % w] = cross.rolling(w).sum()
    for w in (60, 240):
        slope, r2 = _rolling_linfit(c, w)
        out["slope%d" % w] = slope
        out["r2_%d" % w] = r2
    for w in (60, 240, 1440):
        out["hi%d" % w] = h.rolling(w).max()
        out["lo%d" % w] = l.rolling(w).min()
    return out
