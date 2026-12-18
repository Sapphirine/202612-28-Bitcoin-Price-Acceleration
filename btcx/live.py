"""Live detection engine: the same rules as the batch job, fed one update at a time.

The engine keeps the last few thousand finished candles per instrument plus the
candle that is still forming. After every batch of exchange updates it runs
``build_events`` on that window, exactly the function the Spark batch job
applies to history, and reports the events it has not reported before:

* ``stop`` signals while the minute is still open (the forming candle has
  touched the resting stop level), and
* bar-close candidates (the ``trend`` set) right after a candle is confirmed.

It also reports the outcome of every signal it emitted once the rule exit is
known. The engine is plain pandas and has no Spark or cloud dependency, so the
equality of live and batch signals is checked in the unit tests.
"""
import time
import numpy as np
import pandas as pd

from .config import MINUTE_MS, PRESETS, RAW_COLUMNS
from .features import FEATURES, build_events


def signal_id(inst, mode, ts, etype, direction):
    return "%s|%s|%d|%s|%+d" % (inst, mode, int(ts), etype, int(direction))


class LiveEngine:
    def __init__(self, modes=("stop", "trend"), keep=3400, presets=PRESETS):
        self.params = {m: presets[m] for m in modes}
        self.keep = keep
        self.buffer = {}        # inst -> DataFrame of finished candles
        self.partial = {}       # inst -> dict, the candle still forming
        self.seen = set()       # ids of signals already reported (or older than the engine)
        self.open = {}          # id -> signal waiting for its outcome
        self.atr = {}           # inst -> (ts of the last finished bar, its ATR): the yardstick of the stop levels
        self.tried = {}         # (inst, mode) -> (ts, high, low) of the forming candle at the last evaluation
        self.evaluations = 0    # full passes of build_events, for monitoring

    # ------------------------------------------------------------------ state
    def bootstrap(self, inst, candles, recent_bars=480):
        """Load history and mark every event in it as already known.

        Events of the history that are still open are followed like live ones, and the outcomes of events
        that closed within the last ``recent_bars`` bars are returned: a restarted job thereby completes
        the signals its predecessor reported and could not close.
        """
        self.buffer[inst] = candles[RAW_COLUMNS].drop_duplicates("ts").sort_values("ts").tail(self.keep).reset_index(drop=True)
        self.partial.pop(inst, None)
        outcomes = []
        recent = self.last_ts(inst) - recent_bars * MINUTE_MS
        for mode, p in self.params.items():
            ev, _ = build_events(self.buffer[inst], p)
            for row in ev.to_dict("records"):
                sid = signal_id(inst, mode, row["ts"], row["etype"], row["dir"])
                self.seen.add(sid)
                if int(row["closed"]) == 0:
                    self.open[sid] = None
                elif row["exit_ts"] >= recent:
                    outcomes.append(self._outcome(sid, row))
        return outcomes

    @staticmethod
    def _outcome(sid, row):
        return {"signal_id": sid, "exit_ts": int(row["exit_ts"]), "exit_px": float(row["exit_px"]),
                "exit_reason": row["exit_reason"], "bars_held": int(row["bars_held"]),
                "gross_ret": float(row["gross_ret"]), "entry_px": float(row["entry_px"])}

    def last_ts(self, inst):
        buf = self.buffer.get(inst)
        return int(buf["ts"].iloc[-1]) if buf is not None and len(buf) else None

    def _apply(self, inst, msgs):
        """Fold updates into the buffer. Returns True when a candle was confirmed."""
        buf = self.buffer.get(inst)
        last = self.last_ts(inst)
        confirmed = []
        for m in sorted(msgs, key=lambda x: (x["ts"], x["confirm"], x.get("recv_ms", 0))):
            if last is not None and m["ts"] <= last:
                continue                                    # late or duplicate update of a finished bar
            if m["confirm"]:
                confirmed.append([m[c] for c in RAW_COLUMNS])
                last = m["ts"]
                if inst in self.partial and self.partial[inst]["ts"] <= last:
                    del self.partial[inst]
            else:
                self.partial[inst] = m
        if confirmed:
            add = pd.DataFrame(confirmed, columns=RAW_COLUMNS)
            buf = add if buf is None else pd.concat([buf, add], ignore_index=True)
            self.buffer[inst] = buf.drop_duplicates("ts", keep="last").tail(self.keep).reset_index(drop=True)
        return bool(confirmed)

    # ----------------------------------------------------------------- update
    def update(self, msgs, now_ms=None):
        """Process a batch of collector messages. Returns (signals, outcomes) as lists of dicts."""
        now_ms = int(time.time() * 1000) if now_ms is None else now_ms
        signals, outcomes = [], []
        by_inst = {}
        for m in msgs:
            by_inst.setdefault(m["inst"], []).append(m)
        for inst, batch in by_inst.items():
            got_bar = self._apply(inst, batch)
            buf = self.buffer.get(inst)
            if buf is None or len(buf) < self.params[next(iter(self.params))].warmup + 50:
                continue
            trigger_ms = max(m.get("recv_ms", 0) for m in batch)
            for mode, p in self.params.items():
                if p.entry == "close" and not got_bar:
                    continue
                frame = buf
                part = self.partial.get(inst)
                forming = p.entry == "stop" and part is not None and part["ts"] == self.last_ts(inst) + MINUTE_MS
                if forming:
                    # A stop rests K x ATR from the open of the forming candle. Until the candle has travelled
                    # that far, or when its extremes have not moved since the last look, nothing can have changed.
                    key = (part["ts"], part["high"], part["low"])
                    known = self.atr.get(inst)
                    if not got_bar and known is not None and known[0] == self.last_ts(inst):
                        reach = max(part["high"] - part["open"], part["open"] - part["low"])
                        if key == self.tried.get((inst, mode)) or reach < min(p.k_fast, p.k_thrust) * known[1] * (1 - 1e-9):
                            continue
                    self.tried[(inst, mode)] = key
                    frame = pd.concat([buf, pd.DataFrame([[part[c] for c in RAW_COLUMNS]], columns=RAW_COLUMNS)],
                                      ignore_index=True)
                ev, df = build_events(frame, p)
                self.evaluations += 1
                if p.entry == "stop":
                    self.atr[inst] = (self.last_ts(inst), float(df["atr"].iloc[-2 if forming else -1]))
                if ev.empty:
                    continue
                ids = [signal_id(inst, mode, r.ts, r.etype, r.dir) for r in ev.itertuples()]
                for k, sid in enumerate(ids):
                    row = ev.iloc[k]
                    if sid not in self.seen:
                        self.seen.add(sid)
                        sig = {
                            "signal_id": sid, "inst": inst, "mode": mode, "bar_ts": int(row["ts"]),
                            "dir": int(row["dir"]), "etype": row["etype"], "wave": int(row["wave"]),
                            "entry_px": float(row["entry_px"]) if np.isfinite(row["entry_px"]) else None,
                            "atr": float(row["atr_at_signal"]),
                            "features": {f: (float(row[f]) if np.isfinite(row[f]) else 0.0) for f in FEATURES},
                            "exchange_ms": int(trigger_ms), "detect_ms": now_ms,
                        }
                        signals.append(sig)
                        self.open[sid] = sig
                    if sid in self.open and int(row["closed"]) == 1:
                        self.open.pop(sid)
                        outcomes.append(self._outcome(sid, row))
        return signals, outcomes
