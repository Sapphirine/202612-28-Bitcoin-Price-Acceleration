"""Second-by-second decision points for the follow-the-move model: features and outcomes.

The rule-based tests fix what a breakout is. Here nothing is fixed: a model looks at the market every
second while something is happening (and every few seconds while nothing is), and is taught with what came
next. This script prepares that material from the exchange's 1-second candles.

Decision points
    every GRID seconds, and every second for ACTIVE_FOLLOW seconds after an episode starts. An episode
    starts when price moves ACTIVE_Z standard deviations within 3 to 10 seconds after QUIET calm seconds.
    The episode only decides where the model looks every second; it is not an entry rule.

Features (about 110, all known at the close of the decision second)
    returns and acceleration over 1 second to 24 hours, volatility now against the last hours (compression
    and release), where price sits in its recent ranges and how far it has broken out of them, how long ago
    the highs and lows were set, how straight the path was (steady move against back-and-forth), runs of
    same-direction seconds, volume and its up/down split, distance to and slope of the 5 to 120-minute
    averages, how long price has stayed on one side of them and how often it changed sides, and where the
    current episode stands. Every feature exists twice: for the market as it is, and for its mirror image
    (price turned upside down), so that one model serves buying and selling and cannot lean on the drift of
    the sample.

Outcomes
    for each decision point, side, target and entry delay: which comes first after a market order filled at
    the open of the next second (or a few seconds later), a move of X in favour or Y against, with X and Y in
    units of the 1-minute volatility of the last hour. A second that touches both counts as a loss.

Two sources are accepted. ``--raw`` reads the exchange's 1-second candles. ``--ticks`` reads the daily files
of ``collector/okx_ticks.py`` (candles rebuilt from every fill, plus who was the taker), which adds a family
of order-flow features: the share of taker volume that bought, the same for large orders, the number and
size of taker orders, and the largest order and widest sweep of the last seconds on each side.

    python -m analysis.seconds_features --raw 'data/raw_1s/*.csv.gz' --out results/local/sec
    python -m analysis.seconds_features --ticks 'data/ticks/*.npz' --out results/local/sec_flow
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import pandas as pd
from numba import njit, prange

GRID = 5
ACTIVE_Z = 3.0
QUIET = 20
ACTIVE_FOLLOW = 30
EPISODE_KEEP = 60
WARMUP = 86_400 + 3_700
UNIT_FLOOR = 2.0                    # bps; below this the market is too quiet for any move to matter after fees

# name: (target, stop) in units of 1-minute volatility, time limit in seconds, entry delays in seconds
TARGETS = {
    "d3": (3.0, 3.0, 2_400, (1, 2, 3, 4, 5, 7, 10)),      # which way is the next short move
    "d6": (6.0, 6.0, 9_000, (1, 2, 3, 4, 5, 7, 10)),      # ... the next medium move
    "d12": (12.0, 12.0, 14_400, (1,)),                    # ... the next large move
    "t6": (6.0, 2.0, 9_000, (1, 2, 3, 4, 5, 7, 10)),      # goes at once: 6 in favour before 2 against
    "t12": (12.0, 3.0, 14_400, (1,)),                     # goes at once, large: 12 before 3
}
TAIL = 14_400 + 20

RET = (1, 2, 3, 5, 10, 20, 30, 60, 120, 300, 600, 1_200, 1_800, 3_600, 7_200, 14_400, 43_200, 86_400)
RANGE = (30, 60, 300, 900, 1_800, 3_600, 14_400)
BREAK = (60, 300, 900, 3_600, 14_400)
# features that describe the trend of the last hours; dropping them shows how much of a result is "the market
# kept falling" rather than what the last seconds and minutes looked like
LONG_CONTEXT = ("z_7200", "z_14400", "z_43200", "z_86400", "vr_24h", "vol_4h_24h", "width_14400", "pos_14400",
                "brk_up_14400", "brk_dn_14400", "dma_120", "slope_120", "er_3600", "dma_60", "slope_60",
                "above_60", "side_60", "flips_60_30m", "width_3600", "pos_3600", "brk_up_3600", "brk_dn_3600",
                "age_hi_3600", "age_lo_3600")


def load_grid(pattern):
    """All files on one regular 1-second grid: ts and open/high/low/close/quote volume arrays."""
    files = sorted(glob.glob(pattern))
    cols = ["ts", "open", "high", "low", "close", "vol_quote"]
    raw = pd.concat([pd.read_csv(f, usecols=cols) for f in files], ignore_index=True)
    raw = raw.drop_duplicates("ts").sort_values("ts")
    ts = raw["ts"].to_numpy(dtype=np.int64)
    t0, n = int(ts[0]), int((ts[-1] - ts[0]) // 1000 + 1)
    k = (ts - t0) // 1000
    out = {}
    close = np.full(n, np.nan)
    close[k] = raw["close"].to_numpy()
    missing = int(np.isnan(close).sum())
    close = pd.Series(close).ffill().to_numpy()
    for name in ("open", "high", "low"):
        a = np.full(n, np.nan)
        a[k] = raw[name].to_numpy()
        out[name] = np.where(np.isnan(a), close, a)
    out["close"] = close
    vq = np.zeros(n, dtype=np.float32)
    vq[k] = raw["vol_quote"].to_numpy(dtype=np.float32)
    out["vq"] = vq
    return t0, n, out, len(files), missing


FLOW = ("buy_vol", "sell_vol", "buy_big", "sell_big", "buy_max", "sell_max", "buy_orders", "sell_orders", "buy_sweep", "sell_sweep")
CONTRACT = 0.01                     # BTC per contract of BTC-USDT-SWAP
ARCHIVE_UTC_OFFSET_MS = 8 * 3_600_000    # the tick archive cuts its days at midnight Hong Kong time


def load_ticks(pattern, sub_second, last_days=0):
    """Daily tick reductions on one regular 1-second grid; days without a file are filled flat with no volume."""
    files = sorted(glob.glob(pattern))
    if last_days:
        files = files[-last_days:]
    days = [np.datetime64(os.path.basename(f).split("_ticks_")[1][:10]) for f in files]
    d0 = days[0]
    n_days = int((days[-1] - d0) / np.timedelta64(1, "D")) + 1
    n = n_days * 86_400
    out = {k: np.full(n, np.nan) for k in ("open", "high", "low", "close")}
    flow = {k: np.zeros(n, dtype=np.float32) for k in FLOW}
    p100 = np.zeros(n * 10, dtype=np.int32) if sub_second else None
    fills = 0
    for f, d in zip(files, days):
        a = int((d - d0) / np.timedelta64(1, "D")) * 86_400
        z = np.load(f)
        for k in out:
            out[k][a:a + 86_400] = z[k] / 10.0
        for k in FLOW:
            flow[k][a:a + 86_400] = z[k]
        if sub_second:
            p100[a * 10:(a + 86_400) * 10] = z["px100"]
        fills += int(z["trades"])
    missing = int(np.isnan(out["close"]).sum())
    close = pd.Series(out["close"]).ffill().bfill().to_numpy()
    for k in ("open", "high", "low"):
        out[k] = np.where(np.isnan(out[k]), close, out[k])
    out["close"] = close
    out["vq"] = ((flow["buy_vol"] + flow["sell_vol"]) * CONTRACT * close).astype(np.float32)
    if sub_second and missing:
        gaps = np.flatnonzero(p100 == 0)
        p100[gaps] = np.round(close[gaps // 10] * 10.0).astype(np.int32)
    ts0 = int(d0.astype("datetime64[ms]").astype(np.int64)) - ARCHIVE_UTC_OFFSET_MS
    return ts0, n, out, flow, p100, len(files), missing, fills


@njit(parallel=True, cache=True)
def first_touch(po, ph, pl, pc, start, up, dn, cap):
    """Buy at the open of second start[a]: +up[a] or -dn[a], whichever comes first within cap seconds, else the
    move at the time limit. Returns the result (same units as the prices) and the seconds held."""
    m = start.size
    res = np.empty(m, np.float32)
    held = np.empty(m, np.int32)
    for a in prange(m):
        s = start[a]
        e = po[s]
        hi = e + up[a]
        lo = e - dn[a]
        r = np.nan
        t = cap
        for j in range(s, s + cap):
            if pl[j] <= lo:
                r = -dn[a]
                t = j - s
                break
            if ph[j] >= hi:
                r = up[a]
                t = j - s
                break
        if np.isnan(r):
            r = pc[s + cap - 1] - e
        res[a] = r
        held[a] = t
    return res, held


@njit(cache=True)
def episodes(act, quiet, keep):
    """Start second of the episode each second belongs to; -1 when the last start is more than keep seconds back."""
    n = act.size
    start = np.full(n, -1, np.int32)
    last = -1_000_000_000
    cur = -1
    for i in range(n):
        if act[i]:
            if i - last > quiet:
                cur = i
            last = i
        if cur >= 0 and i - cur <= keep:
            start[i] = cur
    return start


@njit(cache=True)
def episode_path(p, start):
    """Move since ten seconds before the episode started and the distance to its highest and lowest price."""
    n = p.size
    move = np.zeros(n, np.float32)
    off_hi = np.zeros(n, np.float32)
    off_lo = np.zeros(n, np.float32)
    cur = -1
    mx = 0.0
    mn = 0.0
    base = 0.0
    for i in range(n):
        s = start[i]
        if s < 0:
            cur = -1
            continue
        if s != cur:
            cur = s
            base = p[s - 10] if s >= 10 else p[0]
            mx = p[s]
            mn = p[s]
            for j in range(s, i):           # the episode was already running when it became the current one
                if p[j] > mx:
                    mx = p[j]
                if p[j] < mn:
                    mn = p[j]
        if p[i] > mx:
            mx = p[i]
        if p[i] < mn:
            mn = p[i]
        move[i] = p[i] - base
        off_hi[i] = p[i] - mx
        off_lo[i] = p[i] - mn
    return move, off_hi, off_lo


@njit(cache=True)
def age_of_max(x, w, idx):
    """Seconds since the maximum of the last w values of x was last touched, at the ascending positions idx."""
    out = np.empty(idx.size, np.float32)
    size = w + 1
    dq = np.empty(size, np.int64)
    head = 0
    tail = 0
    k = 0
    for i in range(x.size):
        while tail != head and x[dq[(tail - 1) % size]] <= x[i]:
            tail = (tail - 1) % size
        dq[tail] = i
        tail = (tail + 1) % size
        if dq[head] <= i - w:
            head = (head + 1) % size
        if k < idx.size and idx[k] == i:
            out[k] = i - dq[head]
            k += 1
    return out


@njit(cache=True)
def sign_runs(r, cap):
    """Signed length of the current run of same-direction seconds; seconds without a change keep the run."""
    out = np.zeros(r.size, np.int16)
    cur = 0
    for i in range(r.size):
        if r[i] > 0:
            cur = cur + 1 if cur > 0 else 1
        elif r[i] < 0:
            cur = cur - 1 if cur < 0 else -1
        if cur > cap:
            cur = cap
        if cur < -cap:
            cur = -cap
        out[i] = cur
    return out


@njit(cache=True)
def stride_runs(p, k, cap):
    """Signed number of consecutive k-second moves in the same direction, ending now."""
    out = np.zeros(p.size, np.int16)
    for i in range(k, p.size):
        d = p[i] - p[i - k]
        prev = out[i - k]
        v = 0
        if d > 0:
            v = prev + 1 if prev > 0 else 1
        elif d < 0:
            v = prev - 1 if prev < 0 else -1
        if v > cap:
            v = cap
        if v < -cap:
            v = -cap
        out[i] = v
    return out


@njit(cache=True)
def side_runs(d, band):
    """Which side of a moving average price is on and for how long (signed log seconds), and the side changes.
    A change needs price to clear the average by the band, so that sitting on the line is not counted."""
    n = d.size
    run = np.zeros(n, np.float32)
    flips = np.zeros(n, np.uint8)
    state = 0
    since = 0
    for i in range(n):
        new = state
        if d[i] > band[i]:
            new = 1
        elif d[i] < -band[i]:
            new = -1
        if new != state:
            if state != 0:
                flips[i] = 1
            state = new
            since = 0
        else:
            since += 1
        run[i] = state * math.log(2.0 + since)
    return run, flips


def volatility(p):
    """1-minute volatility (bps) of the last 1, 4 and 24 hours, at every second."""
    n = p.size
    r60 = np.zeros(n)
    r60[60:] = p[60:] - p[:-60]
    cs = np.cumsum(r60 * r60)
    out = []
    for w in (3_600, 14_400, 86_400):
        m = np.empty(n)
        m[w:] = (cs[w:] - cs[:-w]) / w
        m[:w] = cs[:w] / np.arange(1, w + 1)
        out.append(np.maximum(np.sqrt(m), UNIT_FLOOR))
    return out


def flow_features(put, idx, un, f):
    """Order flow, read for a buyer: f maps buy_* and sell_* to per-second arrays (swapped for the mirror image)."""
    cb = np.cumsum(f["buy_vol"], dtype=np.float64)
    cs = np.cumsum(f["sell_vol"], dtype=np.float64)

    def share(a, b):
        tot = a + b
        return np.where(tot > 0, (a - b) / np.where(tot > 0, tot, 1.0), 0.0)

    vol = {}
    for w in (1, 3, 5, 10, 30, 60, 300, 900, 3_600):
        b, s_ = cb[idx] - cb[idx - w], cs[idx] - cs[idx - w]
        vol[w] = b + s_
        put("flow_%d" % w, share(b, s_))
    gb = np.cumsum(f["buy_big"], dtype=np.float64)
    gs = np.cumsum(f["sell_big"], dtype=np.float64)
    for w in (10, 60, 300):
        b, s_ = gb[idx] - gb[idx - w], gs[idx] - gs[idx - w]
        put("big_flow_%d" % w, np.where(vol[w] > 0, (b - s_) / np.where(vol[w] > 0, vol[w], 1.0), 0.0))
        put("big_share_%d" % w, np.where(vol[w] > 0, (b + s_) / np.where(vol[w] > 0, vol[w], 1.0), 0.0))
    del gb, gs
    ob = np.cumsum(f["buy_orders"], dtype=np.float64)
    os_ = np.cumsum(f["sell_orders"], dtype=np.float64)
    hour_n = (ob[idx] - ob[idx - 3_600]) + (os_[idx] - os_[idx - 3_600])
    hour_size = vol[3_600] / np.maximum(hour_n, 1.0)
    for w in (5, 30, 300):
        nb, ns = ob[idx] - ob[idx - w], os_[idx] - os_[idx - w]
        put("ord_flow_%d" % w, share(nb, ns))
        if w < 300:
            put("ord_rate_%d" % w, np.log(((nb + ns) / w + 0.01) / (hour_n / 3_600 + 0.01)))
    for w in (10, 60):
        nw = (ob[idx] - ob[idx - w]) + (os_[idx] - os_[idx - w])
        put("ord_size_%d" % w, np.log((vol[w] / np.maximum(nw, 1.0) + 1e-3) / (hour_size + 1e-3)))
    del ob, os_, cb, cs
    for w in (3, 10):
        for side in ("buy", "sell"):
            mx = pd.Series(f[side + "_max"]).rolling(w, min_periods=1).max().to_numpy()
            put("max_%s_%d" % (side, w), np.log1p(mx[idx] / (hour_size + 1e-3)))
            sw = pd.Series(f[side + "_sweep"]).rolling(w, min_periods=1).max().to_numpy()
            put("sweep_%s_%d" % (side, w), sw[idx] / un)


def features(F, p, ph, pl, vq, unit, unit4, unit24, start, idx, ts0, flow=None, p100=None, sign=1.0):
    """Fill F (rows = decision points) for the price series given; returns the feature names."""
    names = []

    def put(name, v):
        F[:, len(names)] = v
        names.append(name)

    n = p.size
    un = unit[idx]
    su = un / math.sqrt(60.0)
    pi = p[idx]
    for k in RET:
        put("z_%d" % k, (pi - p[idx - k]) / (su * math.sqrt(k)))
    for k in (3, 5, 10, 30, 60):
        put("acc_%d" % k, (pi - 2.0 * p[idx - k] + p[idx - 2 * k]) / (su * math.sqrt(k)))

    r1 = np.zeros(n)
    r1[1:] = p[1:] - p[:-1]
    cs = np.cumsum(r1 * r1)
    put("unit_log", np.log(un))
    for w in (10, 30, 60, 300, 900):
        put("vr_%d" % w, np.sqrt((cs[idx] - cs[idx - w]) / w) / su)
    put("vr_4h", un / unit4[idx])
    put("vr_24h", un / unit24[idx])

    for w in RANGE:
        hw = pd.Series(ph).rolling(w, min_periods=1).max().to_numpy()
        lw = pd.Series(pl).rolling(w, min_periods=1).min().to_numpy()
        width = hw[idx] - lw[idx]
        safe = np.where(width > 0, width, 1.0)
        put("width_%d" % w, width / (su * math.sqrt(w)))
        put("pos_%d" % w, np.where(width > 0, (pi - lw[idx]) / safe, 0.5))
        if w in BREAK:
            put("brk_up_%d" % w, (pi - hw[idx - 10]) / un)        # above the high that stood ten seconds ago
            put("brk_dn_%d" % w, (lw[idx - 10] - pi) / un)
        del hw, lw
    for w in (300, 3_600):
        put("age_hi_%d" % w, age_of_max(ph, w, idx) / w)
        put("age_lo_%d" % w, age_of_max(-pl, w, idx) / w)

    cs = np.cumsum(np.abs(r1))
    for w in (10, 30, 60, 300, 900, 3_600):
        path = cs[idx] - cs[idx - w]
        put("er_%d" % w, np.where(path > 0, (pi - p[idx - w]) / np.where(path > 0, path, 1.0), 0.0))
    up = np.cumsum(r1 > 0)
    dn = np.cumsum(r1 < 0)
    for w in (10, 30, 60):
        put("upshare_%d" % w, ((up[idx] - up[idx - w]) - (dn[idx] - dn[idx - w])) / w)
    del up, dn
    put("run_1s", sign_runs(r1, 60)[idx])
    put("run_5s", stride_runs(p, 5, 24)[idx])

    cv = np.cumsum(vq, dtype=np.float64)
    hour = (cv[idx] - cv[idx - 3_600]) / 3_600 + 1.0
    for w in (1, 5, 10, 30, 60, 300):
        put("vol_%d" % w, np.log(((cv[idx] - cv[idx - w]) / w + 1.0) / hour))
    four = (cv[idx] - cv[idx - 14_400]) / 14_400 + 1.0
    put("vol_1h_4h", np.log(hour / four))
    put("vol_4h_24h", np.log(four / ((cv[idx] - cv[idx - 86_400]) / 86_400 + 1.0)))
    sv = np.cumsum(np.sign(r1) * vq, dtype=np.float64)
    for w in (5, 10, 30, 60, 300, 900):
        tot = cv[idx] - cv[idx - w]
        put("imb_%d" % w, np.where(tot > 0, (sv[idx] - sv[idx - w]) / np.where(tot > 0, tot, 1.0), 0.0))
    del cv, sv, cs, r1

    cp = np.cumsum(p - p[0])
    for m in (5, 10, 20, 60, 120):
        w = 60 * m
        ma = np.empty(n)
        ma[w:] = (cp[w:] - cp[:-w]) / w + p[0]
        ma[:w] = p[:w]
        d = p - ma
        put("dma_%d" % m, d[idx] / (un * math.sqrt(m)))
        put("slope_%d" % m, (ma[idx] - ma[idx - 15 * m]) / un)
        if m in (10, 20, 60):
            ab = np.cumsum(d > 0)
            put("above_%d" % m, 2.0 * (ab[idx] - ab[idx - 1_800]) / 1_800 - 1.0)
        if m in (20, 60):
            run, flips = side_runs(d, 0.25 * unit)
            put("side_%d" % m, run[idx])
            cf = np.cumsum(flips)
            put("flips_%d_30m" % m, np.log1p(cf[idx] - cf[idx - 1_800]))
            if m == 20:
                put("flips_20_2h", np.log1p(cf[idx] - cf[idx - 7_200]))
        del ma, d
    del cp

    st = start[idx]
    has = st >= 0
    move, off_hi, off_lo = episode_path(p, start)
    put("thr_age", np.where(has, idx - st, EPISODE_KEEP + 1))
    put("thr_move", move[idx] / un)
    put("thr_off_hi", off_hi[idx] / un)
    put("thr_off_lo", off_lo[idx] / un)
    began = np.zeros(n, np.int32)
    began[np.unique(start[start >= 0])] = 1
    cb = np.cumsum(began)
    put("thr_count_30m", cb[idx] - cb[idx - 1_800])

    if flow is not None:
        flow_features(put, idx, un, flow)
    if p100 is not None:                      # the last second in tenths: did the move come at its end?
        e = idx * 10 + 9
        for k in (1, 3, 5):
            put("sub_%d00ms" % k, sign * 1e4 * (np.log(p100[e]) - np.log(p100[e - k])) / (su * math.sqrt(k / 10.0)))

    sec = ts0 // 1000 + idx
    put("hour_sin", np.sin(2 * math.pi * (sec % 86_400) / 86_400))
    put("hour_cos", np.cos(2 * math.pi * (sec % 86_400) / 86_400))
    put("sec_in_min", (sec % 60) / 60.0)
    return names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="", help="1-second candle files (csv.gz)")
    ap.add_argument("--ticks", default="", help="daily tick reductions (npz) instead of candles")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=GRID, help="seconds between routine decision points")
    ap.add_argument("--sub-second", action="store_true", help="with --ticks: also use the 100-ms prices")
    ap.add_argument("--parallel", action="store_true", help="build the two orientations at the same time")
    ap.add_argument("--last-days", type=int, default=0, help="with --ticks: use only the most recent days")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    grid = args.grid

    flow = p100 = None
    fills = 0
    if args.ticks:
        ts0, n, a, flow, p100, n_files, missing, fills = load_ticks(args.ticks, args.sub_second, args.last_days)
    else:
        ts0, n, a, n_files, missing = load_grid(args.raw)
    po, ph, pl, p = (1e4 * np.log(a[k]) for k in ("open", "high", "low", "close"))
    vq = a["vq"]
    del a
    unit, unit4, unit24 = volatility(p)
    s = unit / math.sqrt(60.0)

    act = np.zeros(n, dtype=np.bool_)
    for k in (3, 5, 10):
        act[k:] |= np.abs(p[k:] - p[:-k]) >= ACTIVE_Z * s[k:] * math.sqrt(k)
    start = episodes(act, QUIET, EPISODE_KEEP)
    del act

    lo, hi = WARMUP, n - TAIL
    first = lo + (-(ts0 // 1000 + lo)) % grid
    pick = np.zeros(n, dtype=np.bool_)
    pick[first:hi:grid] = True
    age = np.where(start >= 0, np.arange(n) - start, EPISODE_KEEP + 1)
    pick[lo:hi] |= age[lo:hi] <= ACTIVE_FOLLOW
    idx = np.flatnonzero(pick).astype(np.int64)
    del pick
    print("%d files, %d seconds (%d filled), %d decision points, %d episodes; loaded in %.0f s" % (
        n_files, n, missing, idx.size, np.unique(start[start >= 0]).size, time.time() - t_start), flush=True)

    width = 160
    mirror = None if flow is None else {("sell" + k[3:] if k.startswith("buy") else "buy" + k[4:]): v for k, v in flow.items()}
    jobs = (("F0", (p, ph, pl), flow, 1.0), ("F1", (-p, -pl, -ph), mirror, -1.0))

    def build(tag, prices, fl, sg):
        # filled column by column in memory and written once: a memory-mapped file would be rewritten page by page
        # for every column, which is slower than the disk by orders of magnitude once the file outgrows the cache
        F = np.zeros((idx.size, width), dtype=np.float32)
        found = features(F, prices[0], prices[1], prices[2], vq, unit, unit4, unit24, start, idx, ts0, fl, p100, sg)
        np.save(os.path.join(args.out, tag + ".npy"), F)
        del F
        with open(os.path.join(args.out, tag + ".names.json"), "w") as fn:
            json.dump(found, fn)
        print("%s: %d features, %.0f s" % (tag, len(found), time.time() - t_start), flush=True)

    if args.parallel:                           # the mirror image in a second process (needs the memory twice)
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        procs = [ctx.Process(target=build, args=j) for j in jobs]
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()
            if pr.exitcode != 0:
                raise SystemExit("feature process failed with exit code %s" % pr.exitcode)
    else:
        for j in jobs:
            build(*j)
    names = json.load(open(os.path.join(args.out, "F0.names.json")))
    assert names == json.load(open(os.path.join(args.out, "F1.names.json")))

    meta = pd.DataFrame({"idx": idx, "ts": ts0 + idx * 1000, "unit": unit[idx].astype(np.float32),
                         "grid": ((ts0 // 1000 + idx) % grid == 0), "thr_age": age[idx].astype(np.int16),
                         "thr_start": start[idx]})
    out = {}
    for name, (x, y, cap, delays) in TARGETS.items():
        up = (x * unit[idx]).astype(np.float64)
        dn = (y * unit[idx]).astype(np.float64)
        for d in delays:
            st = idx + d
            rl, hl = first_touch(po, ph, pl, p, st, up, dn, cap)
            rs, hs = first_touch(-po, -pl, -ph, -p, st, up, dn, cap)
            out["%s_long_%d" % (name, d)] = rl
            out["%s_short_%d" % (name, d)] = rs
            if d == 1:
                out["%s_long_held" % name] = hl
                out["%s_short_held" % name] = hs
        print("outcomes %s done, %.0f s" % (name, time.time() - t_start), flush=True)
    # the trade a discretionary follower describes: out when the move stops being a straight line (three residual
    # standard deviations below the fitted line), with a fixed stop two units away; the result in bps before fees
    from analysis.seconds_exits import run_exits
    st = idx + 1
    u = unit[idx].astype(np.float64)
    for side_name, sd in (("long", 1.0), ("short", -1.0)):
        g, h, _ = run_exits(p, po, ph, pl, p, st, np.full(idx.size, sd), 2.0 * u, u, 0, 3.0, 0.0)
        out["w_%s_1" % side_name] = g.astype(np.float32)
        out["w_%s_held" % side_name] = h
    print("outcomes w done, %.0f s" % (time.time() - t_start), flush=True)
    np.savez(os.path.join(args.out, "outcomes.npz"), **out)
    meta.to_parquet(os.path.join(args.out, "meta.parquet"))
    np.save(os.path.join(args.out, "po.npy"), po)
    np.save(os.path.join(args.out, "ph.npy"), ph)
    np.save(os.path.join(args.out, "pl.npy"), pl)
    np.save(os.path.join(args.out, "unit.npy"), unit.astype(np.float32))
    if p100 is not None:
        np.save(os.path.join(args.out, "p100.npy"), p100)
    with open(os.path.join(args.out, "info.json"), "w") as f:
        json.dump({"ts0": ts0, "seconds": n, "files": n_files, "filled": missing, "fills": fills, "features": names,
                   "order_flow": flow is not None, "sub_second": p100 is not None,
                   "long_context": [x for x in LONG_CONTEXT if x in names], "grid": grid,
                   "targets": dict({k: {"target": v[0], "stop": v[1], "limit_s": v[2], "delays": list(v[3])} for k, v in TARGETS.items()},
                                   w={"target": 0.0, "stop": 2.0, "limit_s": 14_400, "delays": [1], "label_min": 10.0,
                                      "exit": "line: three residual standard deviations below the fitted line; fixed stop two units"}),
                   "unit_bps_quantiles": {str(q): round(float(np.quantile(unit[idx], q)), 2) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}, f, indent=1)
    print("done in %.0f s" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
