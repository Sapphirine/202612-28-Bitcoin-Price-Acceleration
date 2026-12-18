"""The trader's setups as scale-free features of the bar that has just closed.

One implementation for research and for the live monitor: ``analysis.playbook`` builds the training matrices with
it, and ``btcx.signals`` scores the latest bar with it. Everything is in units of the bar's own volatility, so the
same function serves bars of any size. numba is optional (the live monitor runs without it; its series are short).
"""
import math

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:                      # pragma: no cover - plain Python is fast enough for a few thousand bars
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

MOM = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000)
ER = (10, 20, 50, 100)
RNG = (5, 20, 50, 100, 200)
MAS = (10, 20, 50, 100, 200)


def shift(x, k):
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:-k]
    return out


def rmax(x, n):
    return pd.Series(x).rolling(n, min_periods=n).max().to_numpy()


def rmin(x, n):
    return pd.Series(x).rolling(n, min_periods=n).min().to_numpy()


def rmean(x, n):
    return pd.Series(x).rolling(n, min_periods=n).mean().to_numpy()


def rsum(x, n):
    return pd.Series(x).rolling(n, min_periods=n).sum().to_numpy()


@njit(cache=True)
def bars_since_max(x, n):
    """For every bar, how many bars ago the highest value of the last n bars was (the latest one on ties)."""
    m = len(x)
    out = np.full(m, np.nan)
    dq = np.empty(m, np.int64)
    head, tail = 0, 0
    for i in range(m):
        while tail > head and x[dq[tail - 1]] <= x[i]:
            tail -= 1
        dq[tail] = i
        tail += 1
        if dq[head] <= i - n:
            head += 1
        if i >= n - 1:
            out[i] = i - dq[head]
    return out


def unit_of(c, span=100):
    r = np.diff(c, prepend=c[0])
    u = pd.Series(r).ewm(span=span, min_periods=span // 2).std().to_numpy()
    return np.maximum(u, 0.5)


def features(o, h, l, c, v, ts, scale, u, buy=None, sell=None):
    """Scale-free description of the bar that has just closed. Mirror the market by passing (-o, -l, -h, -c)."""
    n = len(c)
    F = {}
    r1 = np.diff(c, prepend=c[0])
    for k in MOM:                                           # how far, in units: trend at every horizon, and exhaustion
        F["m%d" % k] = (c - shift(c, k)) / (u * math.sqrt(k))
    path = np.cumsum(np.abs(r1))
    for k in ER:                                            # how straight: +1 a straight rise, 0 back and forth
        F["er%d" % k] = (c - shift(c, k)) / np.maximum(path - shift(path, k), 1e-9)
    for k in RNG:
        hh, ll = rmax(h, k), rmin(l, k)
        F["pos%d" % k] = 2 * (c - ll) / np.maximum(hh - ll, 1e-9) - 1
        F["wid%d" % k] = (hh - ll) / (u * math.sqrt(k))
        hp, lp = shift(hh, 1), shift(ll, 1)
        F["brk%d" % k] = np.where(c > hp, (c - hp) / u, np.where(c < lp, -(lp - c) / u, 0.0))
        F["agehi%d" % k] = bars_since_max(h, k) / k
        F["agelo%d" % k] = bars_since_max(-l, k) / k
        F["below_hi%d" % k] = (hh - c) / u                  # depth of the pullback from the high
        F["above_lo%d" % k] = (c - ll) / u
    ma = {k: rmean(c, k) for k in MAS}
    for k in MAS:
        F["ma%d" % k] = (c - ma[k]) / (u * math.sqrt(k))
        q = max(1, k // 4)
        F["slope%d" % k] = (ma[k] - shift(ma[k], q)) / (u * math.sqrt(q))
    F["stack"] = np.sign(ma[10] - ma[20]) + np.sign(ma[20] - ma[50]) + np.sign(ma[50] - ma[100])
    F["retrace"] = (rmax(h, 20) - c) / np.maximum(rmax(h, 20) - rmin(l, 50), 1e-9)       # share of the last rise given back
    F["rebound"] = (c - rmin(l, 20)) / np.maximum(rmax(h, 50) - rmin(l, 20), 1e-9)
    F["body"] = (c - o) / u
    F["wick_up"] = (h - np.maximum(o, c)) / u
    F["wick_dn"] = (np.minimum(o, c) - l) / u
    F["range1"] = (h - l) / u
    up = (r1 > 0).astype(np.float64)
    for k in (5, 10, 20):
        F["ups%d" % k] = 2 * rmean(up, k) - 1
    for k in (10, 20):                                      # one bar did it (fast) or many did (firm)
        F["one_bar%d" % k] = pd.Series(np.abs(r1)).rolling(k, min_periods=k).max().to_numpy() / np.maximum(rsum(np.abs(r1), k), 1e-9)
    F["vol_fast"] = pd.Series(r1).ewm(span=10, min_periods=5).std().to_numpy() / u
    F["vol_slow"] = u / np.maximum(pd.Series(r1).ewm(span=1000, min_periods=200).std().to_numpy(), 0.5)
    lv = np.log1p(v)
    base = rmean(lv, 100)
    F["volume1"] = lv - base
    F["volume5"] = rmean(lv, 5) - base
    sv = np.sign(r1) * v
    for k in (5, 20):
        F["signed_vol%d" % k] = rsum(sv, k) / np.maximum(rsum(v, k), 1e-9)
    if buy is not None:
        for k in (1, 5, 20):
            b, s = (rsum(buy, k), rsum(sell, k)) if k > 1 else (buy, sell)
            F["flow%d" % k] = (b - s) / np.maximum(b + s, 1e-9)
    per_day = 1_440 // scale
    for k in (120, 240, 480):                               # the move of the last 2, 4 and 8 hours against the last 30 days of such moves
        nb = k // scale
        if nb >= 1:
            mv = c - shift(c, nb)
            sd = pd.Series(mv).rolling(30 * per_day, min_periods=10 * per_day).std().shift(1).to_numpy()
            F["rz%d" % k] = mv / np.maximum(sd, 1e-9)
        else:
            F["rz%d" % k] = np.full(n, np.nan)
    for d in (7, 30, 90):                                   # the larger trend, in days
        nb = d * per_day
        F["trend%dd" % d] = (c - shift(c, nb)) / (u * math.sqrt(nb))
    hour = ((ts + scale * 60_000) // 3_600_000) % 24
    F["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    F["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    F["weekend"] = ((((ts + scale * 60_000) // 86_400_000) + 4) % 7 >= 5).astype(np.float64)
    F["scale"] = np.full(n, math.log2(scale))
    return {k: a.astype(np.float32) for k, a in F.items()}
