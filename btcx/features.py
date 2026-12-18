"""Feature vector of a breakout event.

All features are scale-free (ATR units, ratios or z-scores) and expressed in
the direction of the trade: a positive value always means "in favour of the
breakout", so long and short events share one model. Everything is known at
the close of the signal bar.
"""
import numpy as np
import pandas as pd

from .config import DEFAULT, MINUTE_MS
from .events import add_outcomes, detect_events
from .indicators import add_indicators, regularize, resample

FEATURES = [
    # the signal bar and the minutes just before it
    "f_dir", "f_type_b", "f_type_h", "f_wave", "f_body", "f_range", "f_closepos", "f_upper_wick", "f_lower_wick",
    "f_ret3", "f_ret5", "f_ret10", "f_ret20", "f_dist_ma20", "f_ma20_slope5", "f_rsi",
    "f_relvol1", "f_relvol3", "f_vol_regime", "f_vol_day", "f_atr_rel", "f_natr_bps",
    "f_entry_ma", "f_gap",
    # the regime the breakout comes out of
    "f_prior_run", "f_prior_ext", "f_prior_waves", "f_er60", "f_er120", "f_er240",
    "f_trend60", "f_trend240", "f_r2_60", "f_r2_240", "f_slope60", "f_slope240",
    "f_side60", "f_side240", "f_ncross60", "f_ncross240", "f_range60", "f_range240",
    "f_pos60", "f_pos240", "f_pos1440", "f_break60", "f_break240",
    # higher time frames
    "f_dist_ma60", "f_dist_ma240", "f_dist_ma1440", "f_slope_ma240", "f_slope_ma1440",
    "f_z60", "f_z240", "f_z1440", "f_sig_ratio",
    # position inside the run and the recent history of signals
    "f_bars_in_run", "f_ext", "f_pull", "f_first_entry", "f_open_pnl", "f_since_last_evt",
    "f_prev_ret", "f_prev_same_dir", "f_evts_60", "f_evts_240",
    # clock
    "f_hour_sin", "f_hour_cos", "f_dow", "f_min_to_funding",
]

SEQ_CHANNELS = ["s_ret", "s_body", "s_range", "s_dist_ma20", "s_relvol", "s_upper", "s_lower"]


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.asarray(a, dtype="float64") / np.asarray(b, dtype="float64")
    return np.where(np.isfinite(out), out, np.nan)


def event_features(ev, df, p=DEFAULT):
    """Return ``ev`` with the FEATURES columns added. ``df`` must carry the indicator columns."""
    i = ev["i"].to_numpy()
    s = ev["dir"].to_numpy().astype("float64")
    col = lambda name, lag=0: df[name].to_numpy("float64")[np.clip(i - lag, 0, len(df) - 1)]

    o, h, l, c = col("open"), col("high"), col("low"), col("close")
    a_prev = col("atr", 1)                 # yardstick that does not contain the signal bar
    a = col("atr")
    a_day = col("atr_day")
    sig_day = col("sig1440")
    out = ev.copy()

    out["f_dir"] = s
    out["f_type_b"] = (ev["etype"] == "B").astype("float64").to_numpy()
    out["f_type_h"] = (ev["etype"] == "H").astype("float64").to_numpy()
    out["f_wave"] = ev["wave"].to_numpy("float64")
    out["f_body"] = s * _safe_div(c - o, a_prev)
    out["f_range"] = _safe_div(h - l, a_prev)
    rng = np.where(h > l, h - l, np.nan)
    out["f_closepos"] = np.where(s > 0, _safe_div(c - l, rng), _safe_div(h - c, rng))
    up_wick = _safe_div(h - np.maximum(o, c), a_prev)
    lo_wick = _safe_div(np.minimum(o, c) - l, a_prev)
    out["f_upper_wick"] = np.where(s > 0, up_wick, lo_wick)     # wick against the trade
    out["f_lower_wick"] = np.where(s > 0, lo_wick, up_wick)     # wick behind the trade
    for k in (3, 5, 10, 20):
        out["f_ret%d" % k] = s * _safe_div(c - col("close", k), a_prev)
    out["f_dist_ma20"] = s * _safe_div(c - col("ma20"), a)
    out["f_ma20_slope5"] = s * _safe_div(col("ma20") - col("ma20", 5), a)
    rsi = col("rsi14")
    out["f_rsi"] = np.where(s > 0, rsi, 100.0 - rsi)
    vq = col("vol_quote")
    out["f_relvol1"] = _safe_div(vq, col("vq20", 1))
    out["f_relvol3"] = _safe_div(vq + col("vol_quote", 1) + col("vol_quote", 2), 3.0 * col("vq20", 3))
    out["f_vol_regime"] = _safe_div(col("vq20"), col("vq240"))
    out["f_vol_day"] = _safe_div(col("vq240"), col("vq1440"))
    out["f_atr_rel"] = _safe_div(a, a_day)
    out["f_natr_bps"] = 1e4 * _safe_div(a, c)

    # where the fill sits relative to the trend line, and the gap of the fill bar (stop entries only)
    level = ev["level"].to_numpy("float64")
    at_stop = np.isfinite(level)
    next_open = df["open"].to_numpy("float64")[np.clip(i + 1, 0, len(df) - 1)]
    out["f_entry_ma"] = s * _safe_div(np.where(at_stop, level, c) - col("ma20"), a)
    out["f_gap"] = np.where(at_stop, s * _safe_div(next_open - c, a), 0.0)

    out["f_prior_run"] = np.log1p(ev["prior_run"].to_numpy("float64"))
    out["f_prior_ext"] = ev["prior_ext"].to_numpy("float64")
    out["f_prior_waves"] = ev["prior_waves"].to_numpy("float64")
    # descriptors of the regime are read one bar before the signal bar
    for w in (60, 120, 240):
        out["f_er%d" % w] = col("er%d" % w, 1)
    for w in (60, 240):
        c_then = col("close", w + 1)
        c_before = col("close", 1)
        out["f_trend%d" % w] = s * _safe_div(c_before - c_then, a_prev * np.sqrt(w))
        out["f_r2_%d" % w] = col("r2_%d" % w, 1)
        out["f_slope%d" % w] = s * _safe_div(col("slope%d" % w, 1) * w, a_prev * np.sqrt(w))
        frac = col("frac_above%d" % w, 1)
        out["f_side%d" % w] = np.where(s > 0, frac, 1.0 - frac)
        out["f_ncross%d" % w] = col("ncross%d" % w, 1)
        out["f_range%d" % w] = _safe_div(col("hi%d" % w, 1) - col("lo%d" % w, 1), a_prev * np.sqrt(w))
    for w in (60, 240, 1440):
        hi, lo = col("hi%d" % w), col("lo%d" % w)
        width = np.where(hi > lo, hi - lo, np.nan)
        out["f_pos%d" % w] = np.where(s > 0, _safe_div(c - lo, width), _safe_div(hi - c, width))
    for w in (60, 240):
        hi_b, lo_b = col("hi%d" % w, 1), col("lo%d" % w, 1)
        out["f_break%d" % w] = np.where(s > 0, _safe_div(c - hi_b, a_prev), _safe_div(lo_b - c, a_prev))

    for w in (60, 240, 1440):
        out["f_dist_ma%d" % w] = s * _safe_div(c - col("ma%d" % w), a_day * np.sqrt(w))
        ret_w = np.log(_safe_div(c, col("close", w)))
        out["f_z%d" % w] = s * _safe_div(ret_w, sig_day * np.sqrt(w))
    out["f_slope_ma240"] = s * _safe_div(col("ma240") - col("ma240", 60), a_day * np.sqrt(60))
    out["f_slope_ma1440"] = s * _safe_div(col("ma1440") - col("ma1440", 240), a_day * np.sqrt(240))
    out["f_sig_ratio"] = _safe_div(col("sig60"), sig_day)

    out["f_bars_in_run"] = np.log1p(ev["bars_in_run"].to_numpy("float64"))
    out["f_ext"] = ev["ext"].to_numpy("float64")
    out["f_pull"] = ev["pull"].to_numpy("float64")
    out["f_first_entry"] = ev["run_first_entry"].to_numpy("float64")
    out["f_open_pnl"] = ev["open_pnl"].to_numpy("float64")
    since = ev["since_last_evt"].to_numpy("float64")
    out["f_since_last_evt"] = np.log1p(np.where(since < 0, 1440.0, since))

    out = _history_features(out)

    ts = ev["ts"].to_numpy("int64")
    minute_of_day = (ts // MINUTE_MS) % 1440
    hour = minute_of_day / 60.0
    out["f_hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["f_hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["f_dow"] = ((ts // 86_400_000) + 3) % 7          # 0 = Monday (1970-01-01 was a Thursday)
    to_funding = (480 - minute_of_day % 480) % 480        # OKX funding settles every 8 h (00, 08, 16 UTC)
    out["f_min_to_funding"] = np.minimum(to_funding, 480 - to_funding).astype("float64")
    return out


def _history_features(out):
    """Features built from earlier events only (their outcome must already be known)."""
    n = len(out)
    i = out["i"].to_numpy()
    s = out["dir"].to_numpy()
    prev_ret = np.zeros(n)
    prev_same = np.zeros(n)
    e60 = np.zeros(n)
    e240 = np.zeros(n)
    has_outcome = "exit_i" in out.columns
    exit_i = out["exit_i"].to_numpy() if has_outcome else np.full(n, -1)
    gross = out["gross_ret"].to_numpy() if has_outcome else np.full(n, np.nan)
    atr = out["atr_at_signal"].to_numpy() if has_outcome else np.full(n, np.nan)
    px = out["entry_px"].to_numpy() if has_outcome else np.full(n, np.nan)
    left60 = np.searchsorted(i, i - 60, side="left")
    left240 = np.searchsorted(i, i - 240, side="left")
    last_closed = -1
    ptr = 0
    order_by_exit = np.argsort(np.where(exit_i >= 0, exit_i, np.iinfo("int64").max), kind="stable")
    for j in range(n):
        e60[j] = j - left60[j]
        e240[j] = j - left240[j]
        # most recent earlier event whose exit signal bar is strictly before this signal bar
        while ptr < n and 0 <= exit_i[order_by_exit[ptr]] < i[j]:
            cand = order_by_exit[ptr]
            if cand < j and cand > last_closed:
                last_closed = cand
            ptr += 1
        if last_closed >= 0:
            prev_ret[j] = gross[last_closed] * px[last_closed] / atr[last_closed] if atr[last_closed] > 0 else 0.0
            prev_same[j] = 1.0 if s[last_closed] == s[j] else -1.0
    out["f_prev_ret"] = np.nan_to_num(prev_ret)
    out["f_prev_same_dir"] = prev_same
    out["f_evts_60"] = e60
    out["f_evts_240"] = e240
    return out


def sequence_windows(ev, df, p=DEFAULT):
    """Return an array (events, seq_len, channels) of direction-adjusted bar features."""
    n = len(df)
    c = df["close"].to_numpy("float64")
    o = df["open"].to_numpy("float64")
    h = df["high"].to_numpy("float64")
    l = df["low"].to_numpy("float64")
    ma = df["ma20"].to_numpy("float64")
    atr = df["atr"].to_numpy("float64")
    vq = df["vol_quote"].to_numpy("float64")
    vq20 = df["vq20"].to_numpy("float64")
    L = p.seq_len
    idx = ev["i"].to_numpy()
    dirs = ev["dir"].to_numpy().astype("float64")
    x = np.zeros((len(ev), L, len(SEQ_CHANNELS)), dtype="float32")
    for j, (t, s) in enumerate(zip(idx, dirs)):
        lo = t - L + 1
        if lo < 1:
            continue
        a = atr[t - 1]
        if not a > 0:
            continue
        sl = slice(lo, t + 1)
        prev_c = c[lo - 1:t]
        ch = np.empty((L, len(SEQ_CHANNELS)))
        ch[:, 0] = s * (c[sl] - prev_c) / a
        ch[:, 1] = s * (c[sl] - o[sl]) / a
        ch[:, 2] = (h[sl] - l[sl]) / a
        ch[:, 3] = s * (c[sl] - ma[sl]) / a
        with np.errstate(divide="ignore", invalid="ignore"):
            ch[:, 4] = np.log1p(vq[sl] / vq20[lo - 1:t])
        up = h[sl] - np.maximum(o[sl], c[sl])
        dn = np.minimum(o[sl], c[sl]) - l[sl]
        ch[:, 5] = (up if s > 0 else dn) / a
        ch[:, 6] = (dn if s > 0 else up) / a
        x[j] = np.clip(np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0)
    return x


def build_events(raw, p=DEFAULT, with_sequences=False):
    """Raw candles -> (events with outcomes and features, indicator frame[, sequences])."""
    df = add_indicators(resample(regularize(raw), p.bar_min), p)
    ev = detect_events(df, p)
    ev = ev[ev["i"] >= p.warmup].reset_index(drop=True)
    ev = add_outcomes(ev, df, p)
    ev = event_features(ev, df, p)
    if with_sequences:
        return ev, df, sequence_windows(ev, df, p)
    return ev, df
