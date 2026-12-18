"""Dashboard backend (Cloud Run): serves the page and a small JSON API on top of BigQuery.

    /api/state   candles, the forming candle, signals with outcomes and LLM notes, live statistics
    /api/ask     a question about the recent signals, answered by Gemini from the same data
    /research, /api/research   the paper trades of the research lines (the monitor's state object in the bucket)

BigQuery results are cached for a few seconds, so the query volume does not grow with the number of viewers.
"""
import json
import os
import threading
import time
from datetime import datetime, timezone

from flask import Flask, jsonify, request, send_from_directory
from google.cloud import bigquery

PROJECT = os.environ.get("PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
DATASET = os.environ.get("DATASET", "btc")
INST = os.environ.get("INST", "BTC-USDT-SWAP")
LLM = os.environ.get("LLM", "gemini-3-flash-preview")
LLM_LOCATION = os.environ.get("LLM_LOCATION", "global")
FEE_ROUND_TRIP = float(os.environ.get("FEE_ROUND_TRIP", "0.001"))
CACHE_SECONDS = float(os.environ.get("CACHE_SECONDS", "3"))
ASK_PER_HOUR = int(os.environ.get("ASK_PER_HOUR", "40"))
BUCKET = os.environ.get("BUCKET") or "%s-data" % PROJECT
RESEARCH_STATE = os.environ.get("RESEARCH_STATE", "live/state.json")

app = Flask(__name__, static_folder="static")
bq = bigquery.Client(project=PROJECT)
T = lambda name: "`%s.%s.%s`" % (PROJECT, DATASET, name)
_cache, _lock, _asks = {}, threading.Lock(), []
_gcs = None

CANDLES_SQL = """
WITH live AS (
  SELECT ts, ANY_VALUE(open) open, MAX(high) high, MIN(low) low, ANY_VALUE(close) close, MAX(vol_quote) vol_quote
  FROM {updates}
  WHERE inst = @inst AND confirm = 1 AND publish_time >= TIMESTAMP_MILLIS(@since - 120000) AND ts >= @since
  GROUP BY ts),
hist AS (
  SELECT ts, open, high, low, close, vol_quote FROM {history}
  WHERE inst = @inst AND ts >= @since AND ts NOT IN (SELECT ts FROM live))
SELECT * FROM live UNION ALL SELECT * FROM hist ORDER BY ts
"""
PARTIAL_SQL = """
SELECT ts, open, high, low, close, vol_quote, confirm, recv_ms, UNIX_MILLIS(publish_time) publish_ms
FROM {updates}
WHERE inst = @inst AND publish_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 10 MINUTE)
ORDER BY publish_time DESC, recv_ms DESC LIMIT 1
"""
SIGNALS_SQL = """
SELECT s.signal_id, s.mode, s.bar_ts, s.dir, s.etype, s.wave, s.entry_px, s.atr, s.prob, s.threshold, s.take,
       s.model, s.exchange_ms, s.detect_ms,
       CAST(ROUND(EXP(SAFE_CAST(JSON_VALUE(s.features, '$.f_bars_in_run') AS FLOAT64)) - 2) AS INT64) AS age,
       o.exit_ts, o.exit_px, o.exit_reason, o.bars_held, o.gross_ret, e.text AS note, e.llm_ms
FROM (SELECT * FROM {signals} WHERE inst = @inst AND detected_at >= TIMESTAMP_MILLIS(@since)
        AND (take OR etype IN ('A', 'B'))          -- the rule's entries and the model's picks; other candidates stay in BigQuery
      QUALIFY ROW_NUMBER() OVER (PARTITION BY signal_id ORDER BY detected_at) = 1) s
LEFT JOIN (SELECT * FROM {outcomes} QUALIFY ROW_NUMBER() OVER (PARTITION BY signal_id ORDER BY written_at) = 1) o
  USING (signal_id)
LEFT JOIN (SELECT * FROM {explanations} QUALIFY ROW_NUMBER() OVER (PARTITION BY signal_id ORDER BY written_at) = 1) e
  USING (signal_id)
ORDER BY s.detect_ms DESC LIMIT 800
"""


def query(sql, **params):
    cfg = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter(k, "STRING" if isinstance(v, str) else "INT64", v) for k, v in params.items()])
    sql = sql.format(updates=T("candle_updates"), history=T("candles_1m"), signals=T("signals"),
                     outcomes=T("outcomes"), explanations=T("explanations"))
    return [dict(r) for r in bq.query(sql, job_config=cfg).result()]


def cached(key, fn):
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
    value = fn()
    with _lock:
        _cache[key] = (time.time(), value)
    return value


def summarize(signals, now_ms):
    """Per candidate set: the rule's entries (fast breaks and pullback thrusts) and the model's picks."""
    out = {}
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    for mode in ("stop", "trend"):
        rows = [s for s in signals if s["mode"] == mode]
        lat = sorted(s["detect_ms"] - s["exchange_ms"] for s in rows)
        out[mode] = {"signals": len(rows),
                     "latency_p50_ms": lat[len(lat) // 2] if lat else None,
                     "latency_p95_ms": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None}
        for key, part in (("rule", [s for s in rows if s["etype"] in ("A", "B")]), ("taken", [s for s in rows if s["take"]])):
            closed = [s for s in part if s["gross_ret"] is not None]
            out[mode][key] = len(part)
            out[mode][key + "_closed"] = len(closed)
            out[mode][key + "_gross_bps"] = mean([1e4 * s["gross_ret"] for s in closed])
            out[mode][key + "_win_rate"] = mean([1.0 if s["gross_ret"] > FEE_ROUND_TRIP else 0.0 for s in closed])
    return out


def build_state(minutes):
    now_ms = int(time.time() * 1000)
    since = now_ms - minutes * 60_000
    candles = query(CANDLES_SQL, inst=INST, since=since)
    partial = query(PARTIAL_SQL, inst=INST)
    signals = query(SIGNALS_SQL, inst=INST, since=now_ms - 24 * 3600_000)
    last = partial[0] if partial else None
    return {
        "inst": INST, "now_ms": now_ms, "fee_round_trip": FEE_ROUND_TRIP,
        "candles": [[c["ts"], c["open"], c["high"], c["low"], c["close"], c["vol_quote"]] for c in candles],
        "partial": last if last and not last["confirm"] else None,
        "feed_lag_ms": now_ms - last["publish_ms"] if last else None,
        "signals": signals, "stats": summarize(signals, now_ms),
    }


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/state")
def state():
    minutes = max(30, min(int(request.args.get("minutes", 240)), 1440))
    return jsonify(cached(("state", minutes), lambda: build_state(minutes)))


def research_state():
    from google.cloud import storage
    global _gcs
    if _gcs is None:
        _gcs = storage.Client(project=PROJECT)
    blob = _gcs.bucket(BUCKET).blob(RESEARCH_STATE)
    if not blob.exists():
        return {"error": "the monitor has not written its state yet"}
    return json.loads(blob.download_as_bytes())


@app.get("/research")
def research():
    return send_from_directory(app.static_folder, "research.html")


@app.get("/api/research")
def research_api():
    try:
        return jsonify(cached(("research",), research_state))
    except Exception as exc:          # the page keeps polling
        return jsonify({"error": "state not readable: %s" % type(exc).__name__})


@app.get("/api/ask")
def ask():
    question = (request.args.get("q") or "").strip()[:300]
    if not question:
        return jsonify({"error": "empty question"}), 400
    now = time.time()
    with _lock:
        _asks[:] = [t for t in _asks if now - t < 3600]
        if len(_asks) >= ASK_PER_HOUR:
            return jsonify({"error": "question limit reached, try again later"}), 429
        _asks.append(now)
    data = cached(("state", 240), lambda: build_state(240))
    rows = []
    for s in data["signals"][:150]:
        rows.append({
            "time_utc": datetime.fromtimestamp(s["bar_ts"] / 1000, timezone.utc).strftime("%m-%d %H:%M"),
            "entry": s["mode"], "side": "long" if s["dir"] > 0 else "short", "pattern": s["etype"], "wave": s["wave"],
            "prob": None if s["prob"] is None else round(s["prob"], 3), "taken": s["take"],
            "result_bps": None if s["gross_ret"] is None else round(1e4 * s["gross_ret"], 1),
            "minutes_held": s["bars_held"],
        })
    prompt = (
        "You answer questions about the alerts of a real-time Bitcoin trend monitor. Use only the data below. "
        "Be concise (at most 80 words), state numbers you computed, and do not give investment advice.\n"
        "Columns: entry = stop (filled inside the minute) or trend (decided at the bar close, filled at the next "
        "open); pattern A = fast break of the 20-minute moving average, X = slower cross, B = thrust after a "
        "pullback, H = the move still holding some minutes after its cross; prob = model probability of a move "
        "larger than fees; taken = probability in the model's top tenth; result_bps = result of the rule trade "
        "before fees in basis points (null while open). Round-trip fee: %.0f bps.\n\nSummary by entry: %s\n\n"
        "Alerts of the last 24 hours, newest first:\n%s\n\nQuestion: %s" % (
            1e4 * FEE_ROUND_TRIP, json.dumps(data["stats"]), json.dumps(rows), question))
    from google import genai
    from google.genai import types
    client = genai.Client(vertexai=True, project=PROJECT, location=LLM_LOCATION)
    try:
        config = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW))
    except Exception:           # older SDK: default settings
        config = None
    resp = client.models.generate_content(model=LLM, contents=prompt, config=config)
    return jsonify({"answer": (resp.text or "").strip(), "llm": LLM})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
