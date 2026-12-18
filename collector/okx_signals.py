#!/usr/bin/env python3
"""Live monitor for the research lines that survive the fee (see ``btcx/signals.py``). Paper trades only.

Every minute the last finished 1-minute candle of each instrument is read from the exchange's public REST
interface and the fade rule is evaluated. Every four hours the bar that has just closed is scored by the model
and the trend and target lines are updated. Nothing is sent to the exchange.

The monitor keeps one JSON object (levels per instrument, open positions, closed trades, statistics, a log of
events) in the bucket, where the dashboard reads it, and a copy of its books on local disk so that a restart
continues where it stopped.

    python3 okx_signals.py --bucket MY_BUCKET --model playbook/live/final --state live --work /var/lib/btcx-signals
"""
import argparse
import json
import logging
import math
import os
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btcx import signals as S          # noqa: E402

log = logging.getLogger("okx_signals")
MINUTE, BAR = 60_000, S.SCALE * 60_000
INSTS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LTC", "BCH", "LINK", "AVAX", "DOT")
KEEP = S.MINUTES_NEEDED + 120
BARS_FROM = 1_640_995_200_000          # 2022-01-01, where the research bars start
NOTES = {
    "fade": "back-test 2022-2026, 11 instruments: +20.9 bps per trade after fees, 60% right (t 5.7); lost in 2025; no stop, "
            "half of the trades go more than 1% against the entry first",
    "trend": "walk-forward 2023-2026, 11 instruments: see model.backtest; about one trade in three is right, a few large winners pay",
    "target": "walk-forward 2023-2026: see model.backtest; not confirmed on eleven instruments, recorded for observation only",
}


# ------------------------------------------------------------------------------------------------ exchange
class Rest:
    """Public candles of OKX. Rows are (ts, open, high, low, close, volume in contracts), finished candles only, oldest first."""
    URL = "https://www.okx.com/api/v5/market/"

    def __init__(self, pause=0.11):
        self.pause = pause

    def _get(self, path, **params):
        url = self.URL + path + "?" + "&".join("%s=%s" % kv for kv in params.items())
        err = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "e6893-btc-project/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    body = json.loads(resp.read())
                if body.get("code") == "0":
                    return body["data"]
                err = body.get("msg")
            except Exception as exc:          # timeout, rate limit, DNS
                err = repr(exc)
            time.sleep(0.4 * 2 ** attempt)
        raise RuntimeError("OKX request failed (%s): %s" % (url, err))

    @staticmethod
    def _rows(data):
        return sorted((int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in data if r[8] == "1")

    def recent(self, inst, bar, limit=10):
        return self._rows(self._get("candles", instId=inst + "-USDT-SWAP", bar=bar, limit=min(limit, 300)))

    def since(self, inst, bar, since_ms):
        rows, cursor = {}, None
        while True:
            params = dict(instId=inst + "-USDT-SWAP", bar=bar, limit=300)
            if cursor is not None:
                params["after"] = cursor
            data = self._get("history-candles", **params)
            if not data:
                break
            for r in self._rows(data):
                rows[r[0]] = r
            cursor = min(int(r[0]) for r in data)
            if cursor <= since_ms:
                break
            time.sleep(self.pause)
        return [rows[k] for k in sorted(rows) if k >= since_ms]


# ------------------------------------------------------------------------------------------------ storage
class Bucket:
    def __init__(self, name):
        from google.cloud import storage
        self.bucket = storage.Client().bucket(name)

    def put(self, path, text, content_type="application/json"):
        blob = self.bucket.blob(path)
        blob.cache_control = "no-store"
        blob.upload_from_string(text, content_type=content_type)

    def get(self, path):
        blob = self.bucket.blob(path)
        return blob.download_as_bytes() if blob.exists() else None

    def fetch_folder(self, prefix, dest):
        os.makedirs(dest, exist_ok=True)
        names = []
        for blob in self.bucket.client.list_blobs(self.bucket, prefix=prefix.rstrip("/") + "/"):
            name = os.path.basename(blob.name)
            if name:
                blob.download_to_filename(os.path.join(dest, name))
                names.append(name)
        return names


class Folder:
    """The same interface on local disk (tests and dry runs)."""

    def __init__(self, root):
        self.root = root

    def put(self, path, text, content_type=None):
        full = os.path.join(self.root, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full + ".tmp", "w") as f:
            f.write(text)
        os.replace(full + ".tmp", full)

    def get(self, path):
        full = os.path.join(self.root, path)
        return open(full, "rb").read() if os.path.exists(full) else None

    def fetch_folder(self, prefix, dest):
        src = os.path.join(self.root, prefix)
        if not os.path.isdir(src):
            return []
        os.makedirs(dest, exist_ok=True)
        for name in os.listdir(src):
            with open(os.path.join(src, name), "rb") as a, open(os.path.join(dest, name), "wb") as b:
                b.write(a.read())
        return os.listdir(src)


# ------------------------------------------------------------------------------------------------ series
class Series:
    """Finished candles on a regular grid: ts (start of the candle) and log prices in bps; gaps are filled flat like the research data."""

    def __init__(self, step, keep=None):
        self.step, self.keep = step, keep
        self.ts = np.zeros(0, np.int64)
        self.o, self.h, self.l, self.c, self.v = (np.zeros(0) for _ in range(5))

    def __len__(self):
        return len(self.ts)

    def last(self):
        return int(self.ts[-1]) if len(self.ts) else None

    def extend(self, rows):
        """rows: (ts, open, high, low, close, volume), prices as quoted. Returns how many grid points were added."""
        rows = [r for r in rows if not len(self.ts) or r[0] > self.ts[-1]]
        if not rows:
            return 0
        ts, o, h, l, c, v = [], [], [], [], [], []
        prev_ts, prev_c = (int(self.ts[-1]), float(self.c[-1])) if len(self.ts) else (None, None)
        for r in rows:
            lo, lh, ll, lc = (1e4 * math.log(x) for x in r[1:5])
            while prev_ts is not None and r[0] > prev_ts + self.step:           # a missing candle: flat at the last close, no volume
                prev_ts += self.step
                ts.append(prev_ts); o.append(prev_c); h.append(prev_c); l.append(prev_c); c.append(prev_c); v.append(0.0)
            ts.append(r[0]); o.append(lo); h.append(lh); l.append(ll); c.append(lc); v.append(r[5])
            prev_ts, prev_c = r[0], lc
        self.ts = np.concatenate([self.ts, np.asarray(ts, np.int64)])
        for name, new in (("o", o), ("h", h), ("l", l), ("c", c), ("v", v)):
            setattr(self, name, np.concatenate([getattr(self, name), np.asarray(new, np.float64)]))
        if self.keep and len(self.ts) > self.keep + 600:
            for name in ("ts", "o", "h", "l", "c", "v"):
                setattr(self, name, getattr(self, name)[-self.keep:])
        return len(ts)

    def dump(self):
        return {k: getattr(self, k) for k in ("ts", "o", "h", "l", "c", "v")}

    def load(self, arrays):
        for k in ("ts", "o", "h", "l", "c", "v"):
            setattr(self, k, np.asarray(arrays[k]))


# ------------------------------------------------------------------------------------------------ monitor
class Monitor:
    def __init__(self, source, store, work, model_prefix, state_prefix, insts=INSTS, clock=time.time):
        self.source, self.store, self.work, self.clock = source, store, work, clock
        self.model_prefix, self.state_prefix, self.insts = model_prefix, state_prefix, list(insts)
        os.makedirs(work, exist_ok=True)
        self.minute = {k: Series(MINUTE, KEEP) for k in self.insts}
        self.bars = {k: Series(BAR) for k in self.insts}
        self.fade = {k: S.Fade() for k in self.insts}
        self.done_minute = {k: None for k in self.insts}            # index of the last minute the fade book has seen
        self.done_bar = {k: None for k in self.insts}               # ts of the last bar the model lines have seen
        self.lines = {k: {line: dict(pos=None, free_after=-1) for line in S.LINES} for k in self.insts}
        self.levels, self.scores = {}, {}
        self.closed, self.events = [], []
        self.model, self.model_error, self.parity, self.backtest = None, None, None, None
        self.started = int(self.clock() * 1000)
        self.next_model_try = 0.0

    # ---------------------------------------------------------------- books on disk
    def save_books(self):
        book = dict(fade={k: self.fade[k].state() for k in self.insts}, done_minute=self.done_minute, done_bar=self.done_bar,
                    lines=self.lines, closed=self.closed[-2000:], events=self.events[-300:], started=self.started)
        with open(os.path.join(self.work, "books.json.tmp"), "w") as f:
            json.dump(book, f, default=float)
        os.replace(os.path.join(self.work, "books.json.tmp"), os.path.join(self.work, "books.json"))

    def load_books(self):
        path = os.path.join(self.work, "books.json")
        raw = open(path, "rb").read() if os.path.exists(path) else self.store.get(self.state_prefix + "/books.json")
        if not raw:
            return False
        book = json.loads(raw)
        for k in self.insts:
            if k in book.get("fade", {}):
                self.fade[k] = S.Fade(book["fade"][k])
                self.done_minute[k] = book["done_minute"].get(k)
                self.done_bar[k] = book["done_bar"].get(k)
                self.lines[k] = book["lines"].get(k, self.lines[k])
        self.closed, self.events = book.get("closed", []), book.get("events", [])
        return True

    def save_series(self):
        arrays = {"%s_%s_%s" % (name, k, a): v for name, group in (("minute", self.minute), ("bars", self.bars))
                  for k in self.insts for a, v in group[k].dump().items()}
        np.savez(os.path.join(self.work, "series.tmp.npz"), **arrays)
        os.replace(os.path.join(self.work, "series.tmp.npz"), os.path.join(self.work, "series.npz"))

    def load_series(self):
        path = os.path.join(self.work, "series.npz")
        if not os.path.exists(path):
            return
        z = np.load(path)
        for name, group in (("minute", self.minute), ("bars", self.bars)):
            for k in self.insts:
                if "%s_%s_ts" % (name, k) in z.files:
                    group[k].load({a: z["%s_%s_%s" % (name, k, a)] for a in ("ts", "o", "h", "l", "c", "v")})

    def status(self, phase, **info):
        """A small progress note in the bucket (the state object only exists after the warm-up)."""
        try:
            self.store.put(self.state_prefix + "/status.json", json.dumps(dict(phase=phase, at_ms=int(self.clock() * 1000), **info), default=float))
        except Exception:
            log.exception("status not written")

    # ---------------------------------------------------------------- start
    def warm_up(self):
        now = int(self.clock() * 1000)
        self.load_series()
        for n, k in enumerate(self.insts):
            self.status("warming up", instrument=k, done=n, of=len(self.insts))
            for attempt in range(5):
                try:
                    self.fill(k, now)
                    break
                except Exception as exc:
                    log.warning("%s: history not loaded (%r), attempt %d", k, exc, attempt + 1)
                    time.sleep(20 * (attempt + 1))
            log.info("%s: %d minutes, %d four-hour bars", k, len(self.minute[k]), len(self.bars[k]))
        self.save_series()
        had_books = self.load_books()
        for k in self.insts:
            if self.done_minute[k] is None and len(self.minute[k]):
                self.done_minute[k] = self.minute[k].last() // MINUTE          # a new book starts now: no trades from the past
            if self.done_bar[k] is None and len(self.bars[k]):
                self.done_bar[k] = self.bars[k].last()
        self.load_model()
        for k in self.insts:
            self.refresh_scores(k)
        self.catch_up(now)
        self.status("running", books="restored" if had_books else "new", model="loaded" if self.model else self.model_error, parity=self.parity,
                    minutes={k: len(self.minute[k]) for k in self.insts}, bars={k: len(self.bars[k]) for k in self.insts})
        log.info("warm-up done (%s)", "books restored" if had_books else "new books")

    def fill(self, k, now):
        """History of one instrument up to now: 30 days of minutes for the fade rule, 4-hour bars since 2022 for the model."""
        m = self.minute[k]
        since = now - (KEEP + 5) * MINUTE
        if len(m) and m.ts[0] > now - (S.MINUTES_NEEDED + 5) * MINUTE and m.ts[0] > since + 600 * MINUTE:      # too short to decide: start again
            self.minute[k] = m = Series(MINUTE, KEEP)
        if m.last() is not None and m.last() > since:
            since = m.last() + MINUTE
        m.extend(self.source.since(k, "1m", since))
        b = self.bars[k]
        b.extend(self.source.since(k, "4H", b.last() + BAR if b.last() is not None else BARS_FROM))

    def load_model(self):
        self.next_model_try = self.clock() + 600
        folder = os.path.join(self.work, "model")
        try:
            names = self.store.fetch_folder(self.model_prefix, folder)
            if "final.json" not in names:
                self.model_error = "no model in %s yet" % self.model_prefix
                return
            self.model = S.Model(folder)
            self.model_error = None
            self.parity = self.check_parity(folder)
            self.backtest = self.read_backtest()
            log.info("model loaded: %d features, parity %s", len(self.model.names), self.parity)
        except Exception as exc:
            self.model, self.model_error = None, repr(exc)
            log.exception("model not loaded")

    def read_backtest(self):
        """The walk-forward result of this model family on 4-hour bars (written next to the model by the training job)."""
        raw = self.store.get(os.path.dirname(self.model_prefix.rstrip("/")) + "/playbook_model_live.json")
        if not raw:
            return None
        rep = json.loads(raw)
        sc = rep["scales"].get(str(S.SCALE), {})
        out = dict(test_years=rep.get("test_years"), instruments=len(rep.get("judged_on", [])))
        for line, label in (("trend", "levels"), ("target", "barrier_policy")):
            row = next((r for r in sc.get(label, []) if abs(r["top"] - float(S.TOP)) < 1e-9), None)
            if row and "net_bps" in row["all"]:
                a = row["all"]
                out[line] = dict(n=a["n"], per_year_per_instrument=a["per_year"], right=a["right"], net_bps=a["net_bps"], t=a["t_net"],
                                 by_year={y: v.get("net_bps") for y, v in row["by_year"].items()},
                                 by_instrument={k: v.get("net_bps") for k, v in (row.get("by_instrument") or {}).items()},
                                 tiers=[dict(top=r["top"], n=r["all"]["n"], right=r["all"]["right"], net_bps=r["all"]["net_bps"], t=r["all"]["t_net"])
                                        for r in sc.get(label, []) if "net_bps" in r["all"]])
        raw = self.store.get(os.path.dirname(self.model_prefix.rstrip("/")) + "/playbook_model_new.json")
        if raw:                                          # the same yearly models on instruments they never saw
            new = json.loads(raw)
            out["unseen"] = dict(instruments=len(new["instruments"]),
                                 trend=[dict(top=r["top"], n=r["all"]["n"], right=r["all"]["right"], net_bps=r["all"]["net_bps"], t=r["all"]["t_net"],
                                             positive=r["instruments_positive"]) for r in new["trend"] if "net_bps" in r["all"]])
        return out

    def check_parity(self, folder):
        """Features and scores of the latest research rows, recomputed from exchange candles."""
        path = os.path.join(folder, "parity.npz")
        if not os.path.exists(path):
            return None
        p = np.load(path)
        names = self.model.meta["instruments"]
        out = dict(rows=0, missing=0, features_max_diff=0.0, scores_max_diff={"trend": 0.0, "target": 0.0}, worst_feature=None, by_instrument={})
        key = {"trend": "reg", "target": "cls"}
        for a, k in enumerate(names):
            if k not in self.bars or not len(self.bars[k]):
                continue
            b = self.bars[k]
            worst = 0.0
            for s, side in enumerate(("long", "short")):
                sel = np.flatnonzero((p["inst"] == a) & (p["side"] == s))
                if not len(sel):
                    continue
                idx = np.searchsorted(b.ts, p["end"][sel] - BAR)
                ok = (idx < len(b.ts)) & (b.ts[np.minimum(idx, len(b.ts) - 1)] == p["end"][sel] - BAR)
                out["missing"] += int((~ok).sum())
                if not ok.any():
                    continue
                X, u = self.model.rows(b.o, b.h, b.l, b.c, b.v, b.ts, at=idx[ok])
                want = p["X"][sel][ok]
                both = np.isfinite(X[side]) & np.isfinite(want)
                d = np.where(both, np.abs(X[side] - want), 0.0)
                j = int(np.argmax(d.max(axis=0)))
                if d.max() > out["features_max_diff"]:
                    out["features_max_diff"], out["worst_feature"] = float(d.max()), self.model.names[j]
                worst = max(worst, float(d.max()))
                pred = self.model.predict(X[side])
                for line in pred:
                    out["scores_max_diff"][line] = max(out["scores_max_diff"][line], float(np.abs(pred[line] - p[key[line]][sel][ok]).max()))
                out["rows"] += int(ok.sum())
            out["by_instrument"][k] = round(worst, 5)
        out["features_max_diff"] = round(out["features_max_diff"], 5)
        out["scores_max_diff"] = {a: round(b, 5) for a, b in out["scores_max_diff"].items()}
        return out

    # ---------------------------------------------------------------- one instrument, one minute
    def event(self, **e):
        e["at_ms"] = int(self.clock() * 1000)
        self.events.append(e)
        log.info("event %s", json.dumps(e, default=float))

    def close(self, trade):
        trade["net_bps"] = round(trade["gross_bps"] - S.FEE_BPS, 2)
        trade["gross_bps"] = round(trade["gross_bps"], 2)
        self.closed.append(trade)
        self.event(type="exit", **{k: trade[k] for k in ("line", "inst", "side", "net_bps", "exit_ms", "exit_px", "reason")})

    def step_minute(self, k, i, late):
        """Minute with position i in the buffer of instrument k: the fade book, and entries of the model lines."""
        m = self.minute[k]
        minute = int(m.ts[i]) // MINUTE
        book = self.fade[k]
        cand = None
        if book.pos is None and minute > book.busy_until and i + 1 >= S.MINUTES_NEEDED:
            levels, trend = S.fade_levels(m.c[max(0, i + 1 - S.MINUTES_NEEDED):i + 1])
            cand = S.fade_candidate(levels, trend)
        for ev in book.step(minute, m.o[i], m.h[i], m.l[i], m.c[i], cand):
            if ev["type"] == "signal":
                self.event(type="signal", line="fade", inst=k, side=ev["side"], signal_ms=(minute + 1) * MINUTE, px=S.price(ev["signal_px"]),
                           z=round(ev["z"], 2), move_minutes=ev["k"], hold_minutes=ev["hold"], late=late)
            else:
                self.close(dict(line="fade", inst=k, side=ev["side"], signal_ms=(ev["signal_minute"] + 1) * MINUTE, entry_px=S.price(ev["entry"]),
                                exit_ms=(minute + 1) * MINUTE, exit_px=S.price(ev["exit"]), gross_bps=ev["result"], worst_bps=round(ev["worst"], 1),
                                z=round(ev["z"], 2), move_minutes=ev["k"], reason="time"))
        for line, st in self.lines[k].items():                       # the open of the bar after the signal is the entry
            p = st["pos"]
            if p is not None and p["entry"] is None and int(m.ts[i]) >= p["signal_end"]:
                x = m.o[i] if p["side"] == 1 else -m.o[i]
                p["entry"], p["peak"] = x, x
                self.event(type="entry", line=line, inst=k, side=p["side"], px=S.price(m.o[i]), late=late or int(m.ts[i]) > p["signal_end"])
        self.done_minute[k] = minute

    def step_bar(self, k, j, late):
        """Bar with position j of instrument k has closed: manage the open model trades, then look for new ones."""
        b = self.bars[k]
        end = int(b.ts[j]) + BAR
        for line, (target, cls) in S.LINES.items():
            st = self.lines[k][line]
            p = st["pos"]
            if p is None or p["entry"] is None or end <= p["signal_end"]:
                continue
            side = "long" if p["side"] == 1 else "short"
            oo, hh, ll, cc = S.mirror(side, b.o[j], b.h[j], b.l[j], b.c[j])
            pos = cls(p["entry"], p["unit"], p["age"], p["peak"]) if line == "trend" else cls(p["entry"], p["unit"], p["age"])
            res = pos.update(oo, hh, ll, cc)
            p["age"] = pos.age
            if line == "trend":
                p["peak"] = pos.peak
            if res is not None:
                exit_x = p["entry"] + res
                if line == "target":
                    reason = "stop" if res <= -S.BARRIER_UNITS * p["unit"] + 1e-9 else "target" if res >= S.BARRIER_UNITS * p["unit"] - 1e-9 else "time"
                else:
                    reason = "stop" if res <= -S.STOP_UNITS * p["unit"] + 1e-9 else "time" if p["age"] >= S.CAP_BARS else "trend weakened"
                self.close(dict(line=line, inst=k, side=p["side"], signal_ms=p["signal_end"], entry_px=S.price(p["side"] * p["entry"]),
                                exit_ms=end, exit_px=S.price(p["side"] * exit_x), gross_bps=float(res), unit_bps=round(p["unit"], 1),
                                bars=p["age"], score=p["score"], pct=p["pct"], reason=reason))
                st["pos"], st["free_after"] = None, end
        if self.model is not None and j >= 300:
            sc_j, unit_j = self.model.score(b.o, b.h, b.l, b.c, b.v, b.ts, j)
            scores = dict(scores=sc_j, unit=unit_j)
            if j == len(b) - 1:
                self.set_scores(k, sc_j, unit_j)
            for line in S.LINES:
                st = self.lines[k][line]
                if st["pos"] is not None or end <= st["free_after"]:
                    continue
                side = S.pick(scores["scores"], self.model, line)
                if side is None:
                    continue
                sc = scores["scores"][side][line]
                st["pos"] = dict(side=1 if side == "long" else -1, signal_end=end, entry=None, peak=None, unit=scores["unit"], age=0,
                                 score=round(sc, 4), pct=round(self.model.percentile(line, sc), 4), signal_px=S.price(b.c[j]))
                self.event(type="signal", line=line, inst=k, side=st["pos"]["side"], signal_ms=end, px=S.price(b.c[j]), score=round(sc, 4),
                           pct=st["pos"]["pct"], unit_bps=round(scores["unit"], 1), late=late)
        self.done_bar[k] = int(b.ts[j])

    def set_scores(self, k, scores, unit):
        self.scores[k] = dict(bar_end=int(self.bars[k].ts[-1]) + BAR, unit=unit, scores=scores,
                              pct={side: {line: round(self.model.percentile(line, scores[side][line]), 4) for line in S.LINES} for side in scores})

    def refresh_scores(self, k):
        b = self.bars[k]
        if self.model is None or len(b) <= 300:
            return None
        self.set_scores(k, *self.model.score(b.o, b.h, b.l, b.c, b.v, b.ts))
        return self.scores[k]

    def catch_up(self, now):
        """Everything that closed since the books were last updated, bars and minutes in the order they closed."""
        for k in self.insts:
            m, b = self.minute[k], self.bars[k]
            if not len(m):
                continue
            i = int(np.searchsorted(m.ts, (self.done_minute[k] + 1) * MINUTE)) if self.done_minute[k] is not None else len(m)
            j = int(np.searchsorted(b.ts, self.done_bar[k] + BAR)) if self.done_bar[k] is not None else len(b)
            while i < len(m) or j < len(b):
                bar_end = int(b.ts[j]) + BAR if j < len(b) else None
                if bar_end is not None and (i >= len(m) or bar_end <= int(m.ts[i])):
                    self.step_bar(k, j, late=now - bar_end > 3 * MINUTE)
                    j += 1
                else:
                    self.step_minute(k, i, late=now - (int(m.ts[i]) + MINUTE) > 3 * MINUTE)
                    i += 1

    # ---------------------------------------------------------------- the loop
    def poll(self):
        """Read what closed since the last call and process it. Returns True when every instrument is up to date."""
        now = int(self.clock() * 1000)
        want_minute = now // MINUTE * MINUTE - MINUTE
        want_bar = now // BAR * BAR - BAR
        fresh = True
        for k in self.insts:
            try:
                m, b = self.minute[k], self.bars[k]
                if m.last() is None or b.last() is None:
                    self.fill(k, now)                                  # the warm-up could not load this one
                    if self.done_minute[k] is None:
                        self.done_minute[k], self.done_bar[k] = m.last() // MINUTE, b.last()
                if m.last() < want_minute:
                    gap = (want_minute - m.last()) // MINUTE + 2
                    m.extend(self.source.recent(k, "1m", gap) if gap <= 290 else self.source.since(k, "1m", m.last() + MINUTE))
                if b.last() < want_bar:
                    b.extend(self.source.recent(k, "4H", 6) if want_bar - b.last() <= 4 * BAR else self.source.since(k, "4H", b.last() + BAR))
                fresh = fresh and m.last() == want_minute and b.last() == want_bar
            except Exception as exc:
                fresh = False
                log.warning("%s: %r", k, exc)
        self.catch_up(now)
        return fresh

    def publish(self):
        state = self.snapshot()
        text = json.dumps(state, separators=(",", ":"), default=float)
        self.store.put(self.state_prefix + "/state.json", text)
        self.save_books()
        return state

    def run(self):
        while True:
            try:
                self.warm_up()
                self.publish()
                break
            except Exception as exc:
                log.exception("warm-up failed")
                self.status("warm-up failed, trying again", error=repr(exc))
                time.sleep(120)
        last_series, last_books = self.clock(), 0.0
        while True:
            now = self.clock()
            time.sleep(max(0.2, 60 - now % 60 + 1.5))                 # just after the minute closes
            deadline = self.clock() + 25
            while not self.poll() and self.clock() < deadline:
                time.sleep(1.5)
            if self.model is None and self.clock() > self.next_model_try:
                self.load_model()
                for k in self.insts:
                    self.refresh_scores(k)
            try:
                self.publish()
                if self.clock() - last_books > 900:
                    self.store.put(self.state_prefix + "/books.json", open(os.path.join(self.work, "books.json")).read())
                    last_books = self.clock()
            except Exception as exc:
                log.exception("publish failed")
                self.status("publish failed", error=repr(exc))
            if self.clock() - last_series > 600:
                self.save_series()
                last_series = self.clock()

    # ---------------------------------------------------------------- what the dashboard shows
    def snapshot(self):
        now = int(self.clock() * 1000)
        rows, open_pos = [], []
        for k in self.insts:
            m = self.minute[k]
            if not len(m):
                continue
            last = float(m.c[-1])
            row = dict(inst=k, px=S.price(last), ts=int(m.ts[-1]) + MINUTE, minutes=len(m))
            if len(m) >= S.MINUTES_NEEDED:
                levels, trend = S.fade_levels(m.c[-S.MINUTES_NEEDED:])
                trig = S.fade_triggers(levels, trend, last)
                row["trend30d_pct"] = round(100 * (math.exp(trend / 1e4) - 1), 2)
                row["fade_side"] = trig["side"]
                row["moves"] = {str(n): dict(move_pct=round(100 * (math.exp(lv["move"] / 1e4) - 1), 3), z=round(lv["z"], 2), sd_bps=round(lv["sd"], 1),
                                             trigger_px=S.price(trig["by_move"][n]["level"]) if n in trig["by_move"] else None,
                                             away_pct=round(trig["by_move"][n]["away"] / 100, 3) if n in trig["by_move"] else None)
                                for n, lv in levels.items() if lv}
                if trig["nearest"] is not None:
                    near = trig["by_move"][trig["nearest"]]
                    row["nearest"] = dict(move_minutes=trig["nearest"], trigger_px=S.price(near["level"]), away_pct=round(near["away"] / 100, 3))
            p = self.fade[k].pos
            if p is not None:
                row["fade_open"] = True
                entry = p["entry"] if p["entry"] is not None else p["signal_px"]
                open_pos.append(dict(line="fade", inst=k, side=p["side"], signal_ms=(p["signal_minute"] + 1) * MINUTE, entry_px=S.price(entry),
                                     entered=p["entry"] is not None, exit_due_ms=(p["signal_minute"] + p["hold"] + 1) * MINUTE, z=round(p["z"], 2),
                                     move_minutes=p["k"], now_bps=round(p["side"] * (last - entry), 1), worst_bps=round(p["worst"], 1)))
            sc = self.scores.get(k)
            if sc:
                row["model"] = dict(bar_end=sc["bar_end"], unit_pct=round(sc["unit"] / 100, 3), scores=sc["scores"], pct=sc["pct"],
                                    passes={side: {line: bool(self.model.passes(line, sc["scores"][side][line])) for line in S.LINES} for side in sc["scores"]}
                                    if self.model else None)
            for line in S.LINES:
                p = self.lines[k][line]["pos"]
                if p is None:
                    continue
                d = dict(line=line, inst=k, side=p["side"], signal_ms=p["signal_end"], entered=p["entry"] is not None, unit_pct=round(p["unit"] / 100, 3),
                         bars=p["age"], bars_left=S.CAP_BARS - p["age"], score=p["score"], pct=p["pct"])
                e = p["entry"] if p["entry"] is not None else (math.log(p["signal_px"]) * 1e4) * p["side"]
                d["entry_px"] = S.price(p["side"] * e)
                d["now_bps"] = round(p["side"] * last - e, 1)
                if line == "trend":
                    d["stop_px"] = S.price(p["side"] * (e - S.STOP_UNITS * p["unit"]))
                    d["leave_px"] = S.price(p["side"] * ((p["peak"] if p["peak"] is not None else e) - S.TRAIL_UNITS * p["unit"]))
                else:
                    d["stop_px"] = S.price(p["side"] * (e - S.BARRIER_UNITS * p["unit"]))
                    d["target_px"] = S.price(p["side"] * (e + S.BARRIER_UNITS * p["unit"]))
                open_pos.append(d)
            rows.append(row)
        stats = {}
        for line in ("fade",) + tuple(S.LINES):
            t = [c for c in self.closed if c["line"] == line]
            net = [c["net_bps"] for c in t]
            stats[line] = dict(n=len(t), right=round(sum(c["gross_bps"] > 0 for c in t) / len(t), 3) if t else None,
                               net_bps=round(sum(net) / len(net), 1) if net else None, total_bps=round(sum(net), 1), note=NOTES[line])
        model = None
        if self.model is not None:
            meta = self.model.meta
            model = dict(trained_through_ms=meta["trained_through_ms"], features=len(meta["features"]), instruments=meta["instruments"],
                         top=float(S.TOP), theta={line: self.model.theta[line][S.TOP] for line in S.LINES}, parity=self.parity,
                         backtest=self.backtest)
        return dict(updated_ms=now, started_ms=self.started, fee_bps=S.FEE_BPS, zmin=S.ZMIN, instruments=rows, open=open_pos,
                    closed=self.closed[-200:][::-1], events=self.events[-80:][::-1], stats=stats, model=model, model_error=self.model_error,
                    next_bar_ms=(now // BAR + 1) * BAR,
                    rules=dict(fade="move of 2, 4 or 8 hours at least %g sd of the last 30 days, traded against, only with the 30-day trend; "
                                    "enter at the next minute, leave after half the length of the move; no stop" % S.ZMIN,
                               trend="4-hour bar in the model's top %.0f%%: enter at the next open, stop %g units below, leave on a 4-hour close %g units "
                                     "below the best close, at most %d bars" % (100 * float(S.TOP), S.STOP_UNITS, S.TRAIL_UNITS, S.CAP_BARS),
                               target="4-hour bar in the model's top %.0f%% for the target: target and stop %g units away, at most %d bars" % (
                                   100 * float(S.TOP), S.BARRIER_UNITS, S.CAP_BARS)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--model", default="playbook/live/final", help="folder in the bucket with final.json and the boosters")
    ap.add_argument("--state", default="live", help="folder in the bucket for state.json")
    ap.add_argument("--work", default="/var/lib/btcx-signals")
    ap.add_argument("--inst", default=",".join(INSTS))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Monitor(Rest(), Bucket(args.bucket), args.work, args.model, args.state, args.inst.split(",")).run()


if __name__ == "__main__":
    main()
