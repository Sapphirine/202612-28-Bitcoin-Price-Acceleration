"""The two research lines that survive the fee, in the form the live monitor runs them.

Everything here is pure computation on arrays, with no input or output, so that every piece can be replayed on
history and compared with the back-test it comes from (``tests/test_signals.py``):

  fade     ``analysis.reversal_risk``: the move over the last 2, 4 or 8 hours is at least 5 standard deviations of
           such moves in the previous 30 days; trade against it, but only in the direction of the 30-day return;
           enter at the next minute's open and leave after half the length of the move. No stop.
  trend    ``analysis.playbook_model``, target "reg" on 4-hour bars: enter at the next open when the score is in the
           top 5% of the validation scores; stop 2 units below the entry, leave on a close 3 units below the best
           close, at most 100 bars. A unit is the bar's own volatility.
  target   the same model's target "cls": target and stop 3 units from the entry, at most 100 bars.

Prices are 1e4 * log(price) throughout, so differences are basis points. The short side is the long side of the
mirrored market (negate the prices and swap high and low).
"""
import json
import math
import os

import numpy as np

from .setups import features, unit_of

FEE_BPS = 10.0
MOVES = (120, 240, 480)                 # minutes
LOOKBACK = 30 * 1_440                   # minutes of history for the standard deviation of a move
TREND = 30 * 1_440                      # the larger trend: the return of the last 30 days
ZMIN = 5.0
MINUTES_NEEDED = LOOKBACK + max(MOVES) + 1
SCALE = 240                             # minutes in a bar of the model lines
STOP_UNITS, TRAIL_UNITS, BARRIER_UNITS, CAP_BARS = 2.0, 3.0, 3.0, 100
TOP = "0.05"                            # the share of validation scores a signal must beat


# ------------------------------------------------------------------------------------------------ fade
def fade_levels(c, lookback=LOOKBACK, trend_minutes=TREND):
    """c: log prices (bps) of consecutive minutes, the last one just closed.

    Returns ({k: {"move", "sd", "z", "ref"}}, trend): the move over the last k minutes, the standard deviation of
    k-minute moves over the previous 30 days (the current minute left out), their ratio, the price k minutes ago,
    and the return of the last 30 days. A level is None until there is enough history."""
    n = len(c)
    out = {}
    for k in MOVES:
        if n < lookback + k + 1:
            out[k] = None
            continue
        mv = c[n - lookback - 1:] - c[n - lookback - 1 - k:n - k]          # moves at minutes i-lookback ... i
        sd = float(np.std(mv[:-1], ddof=1))
        out[k] = dict(move=float(mv[-1]), sd=sd, z=float(mv[-1] / sd) if sd > 0 else 0.0, ref=float(c[n - 1 - k]))
    trend = float(c[-1] - c[-1 - trend_minutes]) if n > trend_minutes else 0.0
    return out, trend


def fade_candidate(levels, trend, zmin=ZMIN):
    """The trade the rule takes at this minute, or None: the largest |z| at or above zmin, faded, if the larger trend agrees."""
    best = None
    for k in MOVES:
        lv = levels.get(k)
        if lv and abs(lv["z"]) >= zmin and (best is None or abs(lv["z"]) > abs(levels[best]["z"])):
            best = k
    if best is None:
        return None
    side = -1 if levels[best]["z"] > 0 else 1
    if (side > 0 and not trend > 0) or (side < 0 and not trend < 0):
        return None
    return dict(side=side, k=best, hold=best // 2, z=levels[best]["z"], move=levels[best]["move"], sd=levels[best]["sd"])


def fade_triggers(levels, trend, last, zmin=ZMIN):
    """Where the price would have to be right now for a signal: per move length, and the nearest one.

    With a rising 30-day trend only a fall is traded (a buy), with a falling one only a rise (a sell)."""
    side = 1 if trend > 0 else (-1 if trend < 0 else 0)
    rows, nearest = {}, None
    for k in MOVES:
        lv = levels.get(k)
        if not lv or not lv["sd"] > 0 or side == 0:
            continue
        level = lv["ref"] - side * zmin * lv["sd"]                         # log price at which z reaches the threshold
        away = side * (last - level)                                       # bps still to go (negative: already through)
        rows[k] = dict(level=level, away=away)
        if nearest is None or away < rows[nearest]["away"]:
            nearest = k
    return dict(side=side, by_move=rows, nearest=nearest)


class Fade:
    """One instrument, one position at a time, exactly as ``analysis.reversal_risk.fade`` walks the history.

    Feed every finished minute in order. ``minute`` is the index of the minute (ts // 60000); o and c are log prices."""

    def __init__(self, state=None):
        self.pos = (state or {}).get("pos")              # None, or a dict (see step)
        self.busy_until = (state or {}).get("busy_until", -1)

    def state(self):
        return dict(pos=self.pos, busy_until=self.busy_until)

    def step(self, minute, o, h, l, c, candidate):
        """candidate: ``fade_candidate`` for this minute (it is only used when the book is free). Returns a list of events."""
        events = []
        p = self.pos
        if p is not None:
            if p["entry"] is None and minute == p["signal_minute"] + 1:
                p["entry"] = o                                              # the open of the minute after the signal
                p["worst"] = 0.0
            if p["entry"] is not None:
                adverse = p["entry"] - l if p["side"] > 0 else h - p["entry"]
                p["worst"] = max(p["worst"], adverse)
            if minute >= p["signal_minute"] + p["hold"]:
                if p["entry"] is not None:
                    res = p["side"] * (c - p["entry"])
                    events.append(dict(type="exit", minute=minute, result=res, exit=c, **{k: p[k] for k in ("side", "k", "hold", "z", "signal_minute", "entry", "worst")}))
                self.pos, self.busy_until = None, minute
                return events
            return events
        if candidate is not None and minute > self.busy_until:
            self.pos = dict(signal_minute=minute, entry=None, worst=0.0, signal_px=c, **candidate)
            events.append(dict(type="signal", minute=minute, signal_px=c, **candidate))
        return events


# ------------------------------------------------------------------------------------------------ the model lines
class Trend:
    """The managed trade of ``analysis.playbook.managed``: stop when wrong, leave when the move weakens. Long-side prices."""

    def __init__(self, entry, unit, age=0, peak=None):
        self.entry, self.unit, self.age = entry, unit, age
        self.stop = entry - STOP_UNITS * unit
        self.peak = entry if peak is None else peak

    def leave_below(self):
        return self.peak - TRAIL_UNITS * self.unit

    def update(self, o, h, l, c):
        """One finished bar after the signal bar. Returns the result in bps when the trade ends, else None."""
        self.age += 1
        if o <= self.stop:
            return o - self.entry
        if l <= self.stop:
            return self.stop - self.entry
        if c > self.peak:
            self.peak = c
        if c <= self.peak - TRAIL_UNITS * self.unit or self.age >= CAP_BARS:
            return c - self.entry
        return None


class Target:
    """The symmetric barrier of ``analysis.playbook.barrier``: target and stop 3 units away; the stop counts when both are hit."""

    def __init__(self, entry, unit, age=0):
        self.entry, self.unit, self.age = entry, unit, age
        self.up, self.dn = entry + BARRIER_UNITS * unit, entry - BARRIER_UNITS * unit

    def update(self, o, h, l, c):
        self.age += 1
        if l <= self.dn:
            return -BARRIER_UNITS * self.unit
        if h >= self.up:
            return BARRIER_UNITS * self.unit
        if self.age >= CAP_BARS:
            return c - self.entry
        return None


LINES = {"trend": ("reg", Trend), "target": ("cls", Target)}


class Model:
    """The models fitted by ``analysis.playbook_model --final``: feature order, thresholds, one booster per target and seed."""

    def __init__(self, folder):
        import lightgbm as lgb
        self.meta = json.load(open(os.path.join(folder, "final.json")))
        self.names = self.meta["features"]
        self.boosters = {t: [lgb.Booster(model_file=os.path.join(folder, "%s_seed%d.txt" % (t, s))) for s in self.meta["seeds"]]
                         for t in self.meta["targets"]}
        self.scale = self.meta["targets"]["reg"]["scales"][str(SCALE)]
        self.theta = {line: {q: v for q, v in self.meta["targets"][t]["scales"][str(SCALE)]["theta"].items()} for line, (t, _) in LINES.items()}
        self.grid = {line: sorted((float(q), v) for q, v in self.meta["targets"][t]["scales"][str(SCALE)]["validation_quantiles"].items())
                     for line, (t, _) in LINES.items()}

    def rows(self, o, h, l, c, v, ts, at=None):
        """Feature rows (long, short) of the bars with indices ``at`` (default: the last bar), and the unit of every bar."""
        u = unit_of(c)
        at = np.asarray([len(c) - 1] if at is None else at)
        out = {}
        for side, (oo, hh, ll, cc) in (("long", (o, h, l, c)), ("short", (-o, -l, -h, -c))):
            F = features(oo, hh, ll, cc, v, ts, SCALE, u)
            out[side] = np.column_stack([F[k][at] for k in self.names]).astype(np.float32)
        return out, u

    def predict(self, X):
        return {line: np.mean([b.predict(X) for b in self.boosters[t]], axis=0) for line, (t, _) in LINES.items()}

    def score(self, o, h, l, c, v, ts, at=None):
        """Scores of one bar (default: the one that has just closed): {side: {line: score}}, and its unit.
        Every feature looks back only, so a bar inside the series gets the scores it had when it closed."""
        at = len(c) - 1 if at is None else at
        X, u = self.rows(o, h, l, c, v, ts, [at])
        return {side: {line: float(p[0]) for line, p in self.predict(X[side]).items()} for side in X}, float(u[at])

    def percentile(self, line, score):
        """Where the score sits among the validation scores of this scale (0..1, coarse)."""
        g = self.grid[line]
        qs, vs = [a for a, _ in g], [b for _, b in g]
        return float(np.interp(score, vs, qs, left=0.0, right=1.0))

    def passes(self, line, score, top=TOP):
        return score >= self.theta[line][top]


def pick(scores, model, line, top=TOP):
    """The side the line takes on this bar: the better side when both pass, else the one that passes, else None."""
    ok = [(scores[side][line], side) for side in ("long", "short") if model.passes(line, scores[side][line], top)]
    return max(ok)[1] if ok else None


def mirror(side, o, h, l, c):
    return (o, h, l, c) if side == "long" else (-o, -l, -h, -c)


def price(x):
    return math.exp(x / 1e4)
