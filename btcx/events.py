"""Breakout events on 1-minute candles: detection, exit and outcome.

A *run* is a stretch of bars whose close stays on one side of the MA20. A run
starts at a cross and ends at the next cross.

Entry A (fast break)       price breaks through the MA20 with a fast move of at
                           least K_FAST x ATR, after at least MIN_PRIOR bars on
                           the other side.
Entry B (pullback thrust)  inside a run the close first moves D_CLEAR x ATR
                           beyond the MA20, then retraces P_PULL x ATR from its
                           best close without ending the run, then a fast move
                           of K_THRUST x ATR prints in the run direction. A run
                           can produce several such waves.
Exit                       the close crosses back through the MA20 (the run
                           ends), or MAX_HOLD bars have passed.

Two execution models are supported (``Params.entry``):

``close``  the fast move is measured on a finished bar (body = close - open);
           the signal exists at the close of bar t and is filled at the open
           of bar t + 1.
``stop``   a stop order rests at open +/- K x ATR of every bar; the signal is
           the order being touched inside bar t + 1 and the fill is the order
           price. Everything the order depends on is known at the close of
           bar t.

In both cases the column ``i`` is the last finished bar before the fill, and
every feature of an event is computed from bars up to ``i`` only.

With bar-close entries two more kinds of row can be requested. They describe
the same runs without changing the A and B rows:

Cross X (``all_crosses``)  a cross of the MA20 that is not an entry A.
Hold H (``ages``)          the run is still intact this many bars after its
                           cross. The exit and the outcome are those of a trade
                           opened at that bar.
"""
import numpy as np
import pandas as pd

from .config import DEFAULT

EVENT_COLUMNS = [
    "i", "ts", "dir", "etype", "wave", "run_start", "bars_in_run", "prior_run", "prior_ext",
    "prior_waves", "ext", "pull", "run_first_entry", "since_last_evt", "open_pnl", "level",
]


def detect_events(df, p=DEFAULT):
    """Scan a frame that already has ``ma20`` and ``atr`` and return one row per signal."""
    c = df["close"].to_numpy("float64")
    o = df["open"].to_numpy("float64")
    h = df["high"].to_numpy("float64")
    l = df["low"].to_numpy("float64")
    ma = df["ma20"].to_numpy("float64")
    atr = df["atr"].to_numpy("float64")
    ts = df["ts"].to_numpy("int64")
    n = len(c)
    stop = p.entry == "stop"
    if p.entry not in ("close", "stop"):
        raise ValueError("Params.entry must be 'close' or 'stop'")
    every_cross = p.all_crosses and not stop
    ages = frozenset() if stop else frozenset(int(a) for a in p.ages)

    rows = []
    run_dir = 0
    run_start = -1
    run_len = 0
    ext = 0.0
    best = np.nan
    cleared = False
    pulled = False
    pull_depth = 0.0
    wave = 0
    prior_run = 0
    prior_ext = 0.0
    prior_waves = 0
    first_entry_px = np.nan
    last_evt = -1

    def emit(i, s, etype, wave_no, level, first, open_pnl, in_run, run_ext, depth, p_run, p_ext, p_waves, start_i):
        nonlocal last_evt
        rows.append((i, ts[i], s, etype, wave_no, start_i, in_run, p_run, p_ext, p_waves, run_ext, depth,
                     first, i - last_evt if last_evt >= 0 else -1, open_pnl, level))
        last_evt = i

    start = max(p.ma, p.atr_n) + 2
    for t in range(start, n):
        a = atr[t - 1]
        m = ma[t]
        m_prev = ma[t - 1]
        if not (a > 0.0) or m != m or m_prev != m_prev:
            continue
        live = 1e4 * a / c[t - 1] >= p.min_natr_bps
        stop_a_level = np.nan

        if stop and run_dir != 0 and live:
            # entry A: stop order against the current run, beyond the MA20
            s = -run_dir
            lvl = o[t] + s * p.k_fast * a
            touched = h[t] >= lvl if s > 0 else l[t] <= lvl
            if run_len >= p.min_prior and s * (lvl - m_prev) > 0 and touched:
                emit(t - 1, s, "A", 1, lvl, 1, 0.0, 0, 0.0, 0.0, run_len, ext, wave, t)
                stop_a_level = lvl
            # entry B: stop order with the current run, armed after a pullback
            if cleared and pulled:
                s = run_dir
                lvl = o[t] + s * p.k_thrust * a
                touched = h[t] >= lvl if s > 0 else l[t] <= lvl
                if touched:
                    wave += 1
                    first = 1 if first_entry_px != first_entry_px else 0
                    open_pnl = 0.0 if first else s * (c[t - 1] - first_entry_px) / a
                    emit(t - 1, s, "B", wave, lvl, first, open_pnl, run_len, ext, pull_depth,
                         prior_run, prior_ext, prior_waves, run_start)
                    if first:
                        first_entry_px = lvl
                    pulled, pull_depth = False, 0.0

        # ---- bookkeeping at the close of bar t (identical in both modes)
        if c[t] > m:
            s = 1
        elif c[t] < m:
            s = -1
        else:
            s = run_dir if run_dir != 0 else 1
        body = s * (c[t] - o[t]) / a
        d = s * (c[t] - m) / a

        if s != run_dir:
            prior_run, prior_ext, prior_waves = run_len, ext, wave
            run_dir, run_start, run_len = s, t, 1
            ext, best = d, c[t]
            cleared = d >= p.d_clear
            pulled, pull_depth, wave = False, 0.0, 0
            first_entry_px = np.nan
            if stop:
                if stop_a_level == stop_a_level:      # the stop entry of this bar started the run
                    wave, first_entry_px = 1, stop_a_level
            elif live and prior_run >= p.min_prior and body >= p.k_fast:
                wave = 1
                emit(t, s, "A", 1, np.nan, 1, 0.0, run_len, ext, 0.0, prior_run, prior_ext, prior_waves, run_start)
                first_entry_px = c[t]
            elif every_cross and prior_run > 0:
                emit(t, s, "X", 0, np.nan, 1, 0.0, run_len, ext, 0.0, prior_run, prior_ext, prior_waves, run_start)
            continue

        run_len += 1
        if not stop and live and cleared and pulled and body >= p.k_thrust:
            wave += 1
            first = 1 if first_entry_px != first_entry_px else 0
            open_pnl = 0.0 if first else s * (c[t] - first_entry_px) / a
            emit(t, s, "B", wave, np.nan, first, open_pnl, run_len, max(ext, d), pull_depth,
                 prior_run, prior_ext, prior_waves, run_start)
            if first:
                first_entry_px = c[t]
            pulled, pull_depth = False, 0.0
            best = c[t]
            is_b = True
        else:
            is_b = False
        if s * (c[t] - best) > 0:
            best = c[t]
        if d > ext:
            ext = d
        if d >= p.d_clear:
            cleared = True
        if cleared:
            depth = s * (best - c[t]) / a
            if depth >= p.p_pull:
                pulled = True
                if depth > pull_depth:
                    pull_depth = depth
        if run_len - 1 in ages and not is_b:
            first = 1 if first_entry_px != first_entry_px else 0
            open_pnl = 0.0 if first else s * (c[t] - first_entry_px) / a
            emit(t, s, "H", wave, np.nan, first, open_pnl, run_len, ext, s * (best - c[t]) / a,
                 prior_run, prior_ext, prior_waves, run_start)

    ev = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    for col in ("i", "ts", "run_start"):
        ev[col] = ev[col].astype("int64")
    for col in ("dir", "wave", "bars_in_run", "prior_run", "prior_waves", "run_first_entry", "since_last_evt"):
        ev[col] = ev[col].astype("int32")
    return ev.sort_values(["i", "etype"], kind="stable").reset_index(drop=True)


def add_outcomes(ev, df, p=DEFAULT):
    """Simulate the rule exit for every event and attach the outcome columns.

    The fill happens in bar i + 1 (at its open, or at the stop level). The exit
    signal is the first close on the wrong side of the MA20 from bar i + 1 on,
    filled at the following open. Events whose exit is not yet known get
    ``closed = 0`` and NaN outcomes.
    """
    c = df["close"].to_numpy("float64")
    o = df["open"].to_numpy("float64")
    h = df["high"].to_numpy("float64")
    l = df["low"].to_numpy("float64")
    ma = df["ma20"].to_numpy("float64")
    atr = df["atr"].to_numpy("float64")
    ts = df["ts"].to_numpy("int64")
    n = len(c)

    side = np.where(c > ma, 1, np.where(c < ma, -1, 0))
    k = len(ev)
    exit_sig = np.full(k, -1, dtype="int64")
    closed = np.zeros(k, dtype="int8")
    entry_px = np.full(k, np.nan)
    exit_px = np.full(k, np.nan)
    gross = np.full(k, np.nan)
    mfe = np.full(k, np.nan)
    mae = np.full(k, np.nan)
    bars_held = np.full(k, -1, dtype="int32")
    reason = np.empty(k, dtype=object)
    reason[:] = ""
    tb = np.full(k, np.nan)

    idx = ev["i"].to_numpy()
    dirs = ev["dir"].to_numpy()
    level = ev["level"].to_numpy("float64")
    for j in range(k):
        t, s = int(idx[j]), int(dirs[j])
        if t + 1 >= n:
            continue
        a = atr[t]
        if not a > 0.0:                   # exchange outage: flat filled candles, nothing to trade
            continue
        at_stop = level[j] == level[j]
        e = level[j] if at_stop else o[t + 1]
        entry_px[j] = e
        last = min(t + p.max_hold, n - 1)
        u = t + 1
        why = ""
        while u <= last:
            if side[u] == -s:
                why = "ma_cross"
                break
            u += 1
        if not why:
            if t + p.max_hold <= n - 1:
                u, why = t + p.max_hold, "max_hold"
            else:
                continue
        if u + 1 >= n:
            continue
        exit_sig[j] = u
        exit_px[j] = o[u + 1]
        closed[j] = 1
        reason[j] = why
        bars_held[j] = u - t
        gross[j] = s * (exit_px[j] / e - 1.0)
        hi, lo = h[t + 1:u + 1].copy(), l[t + 1:u + 1].copy()
        if at_stop:                       # in the fill bar only the path after the fill counts
            if s > 0:
                lo[0] = min(c[t + 1], e)
            else:
                hi[0] = max(c[t + 1], e)
        if s > 0:
            mfe[j], mae[j] = (hi.max() - e) / a, (lo.min() - e) / a
        else:
            mfe[j], mae[j] = (e - lo.min()) / a, (e - hi.max()) / a

        # Triple-barrier outcome, independent of the exit rule: +2 ATR before -1 ATR within 30 bars.
        if t + 31 < n:
            up, dn = e + s * 2.0 * a, e - s * 1.0 * a
            res = 0.0
            for v in range(t + 1, t + 31):
                lo_v, hi_v = l[v], h[v]
                if at_stop and v == t + 1:
                    if s > 0:
                        lo_v = min(c[v], e)
                    else:
                        hi_v = max(c[v], e)
                if (lo_v <= dn) if s > 0 else (hi_v >= dn):
                    res = -1.0
                    break
                if (hi_v >= up) if s > 0 else (lo_v <= up):
                    res = 1.0
                    break
            tb[j] = res

    out = ev.copy()
    out["entry_px"] = entry_px
    out["exit_px"] = exit_px
    out["exit_i"] = exit_sig
    out["exit_ts"] = np.where(exit_sig >= 0, ts[np.clip(exit_sig, 0, n - 1)], -1)
    out["closed"] = closed
    out["exit_reason"] = reason
    out["bars_held"] = bars_held
    out["gross_ret"] = gross
    out["mfe_atr"] = mfe
    out["mae_atr"] = mae
    out["tb30"] = tb
    out["atr_at_signal"] = atr[np.clip(idx, 0, n - 1)] if k else np.zeros(0)
    return out
