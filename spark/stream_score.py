"""Spark Structured Streaming job: Pub/Sub candle updates -> breakout signals in BigQuery.

    collector VM -> Pub/Sub topic -> [this job] -> BigQuery (signals, outcomes, explanations)

* Source. Spark ships no connector for standard Pub/Sub, so the job registers
  a small Python data source (Spark 4 Python Data Source API) that pulls from a
  subscription and acknowledges messages when the micro-batch is committed.
* Detection. Each micro-batch is handed to ``btcx.live.LiveEngine``, which runs
  the same ``build_events`` function as the batch job on the latest window.
* Scoring. New signals are scored with the Spark MLlib pipeline trained by
  ``spark/train_mllib.py`` and compared with the threshold chosen on validation data.
* Sinks. Signals and trade outcomes are streamed into BigQuery; a Gemini model
  on Vertex AI writes a two-sentence explanation of every signal off the hot path.

    spark-submit --py-files btcx.zip spark/stream_score.py --project P \
        --subscription okx-candles-spark --models gs://BUCKET/models --config gs://BUCKET/models/live.json
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql.datasource import DataSource, SimpleDataSourceStreamReader

from btcx.config import DEFAULT
from btcx.features import FEATURES
from btcx.live import LiveEngine
from btcx.okx import fetch_recent


# --------------------------------------------------------------------------- Pub/Sub source
_PUBSUB = {"client": None, "pending": {}}     # lives in the driver-side reader process, never pickled


def _subscriber():
    if _PUBSUB["client"] is None:
        from google.cloud import pubsub_v1
        _PUBSUB["client"] = pubsub_v1.SubscriberClient()
    return _PUBSUB["client"]


class PubSubReader(SimpleDataSourceStreamReader):
    """Pulls messages on the driver; acknowledges them once Spark has committed the batch.

    Spark pickles the reader object when it plans a batch, so the object itself only
    holds plain settings; the gRPC client and the list of unacknowledged messages are
    kept at module level.
    """

    def __init__(self, options):
        self.subscription = options["subscription"]
        self.max_messages = int(options.get("maxMessages", 500))

    def initialOffset(self):
        return {"n": 0}

    def read(self, start):
        from google.api_core import exceptions
        rows, acks = [], []
        try:
            resp = _subscriber().pull(subscription=self.subscription, max_messages=self.max_messages, timeout=0.8)
            for rm in resp.received_messages:
                rows.append((rm.message.data.decode("utf-8"),
                             int(rm.message.publish_time.timestamp() * 1000), rm.message.message_id))
                acks.append(rm.ack_id)
        except (exceptions.DeadlineExceeded, exceptions.ServiceUnavailable, exceptions.RetryError):
            pass
        end = {"n": start["n"] + len(rows)}
        if acks:
            _PUBSUB["pending"][end["n"]] = acks
        return iter(rows), end

    def readBetweenOffsets(self, start, end):
        # Pub/Sub cannot replay by offset; unacknowledged messages are redelivered by the service instead.
        return iter([])

    def commit(self, end):
        done = [k for k in _PUBSUB["pending"] if k <= end["n"]]
        ack_ids = [a for k in done for a in _PUBSUB["pending"].pop(k)]
        for i in range(0, len(ack_ids), 1000):
            _subscriber().acknowledge(subscription=self.subscription, ack_ids=ack_ids[i:i + 1000])


class PubSubSource(DataSource):
    @classmethod
    def name(cls):
        return "pubsub"

    def schema(self):
        return "data string, publish_ms long, message_id string"

    def simpleStreamReader(self, schema):
        return PubSubReader(self.options)


# --------------------------------------------------------------------------- scoring and sinks
class Scorer:
    """Loads one MLlib pipeline per entry mode and scores signal feature dicts."""

    def __init__(self, spark, models_path, config):
        self.spark = spark
        self.config = config
        self.models = {}
        for mode, cfg in config.get("modes", {}).items():
            self.models[mode] = PipelineModel.load("%s/%s/%s" % (models_path, mode, cfg["model"]))

    def score(self, signals):
        for mode in {s["mode"] for s in signals}:
            batch = [s for s in signals if s["mode"] == mode]
            cfg = self.config.get("modes", {}).get(mode)
            if cfg is None or mode not in self.models:
                for s in batch:
                    s.update(prob=None, threshold=None, take=None, model="none")
                continue
            prob = self._local(mode, batch) or self._transform(mode, batch)
            for s in batch:
                s["prob"] = float(prob[s["signal_id"]])
                s["threshold"] = float(cfg["threshold"])
                s["take"] = bool(s["prob"] >= s["threshold"])
                s["model"] = "%s/%s" % (mode, cfg["model"])

    def _local(self, mode, batch):
        """Score on the driver with the fitted MLlib model itself: no Spark job, a few milliseconds.

        Possible when the pipeline is an assembler followed by a classifier (the tree models). The numbers are
        the ones ``transform`` returns.
        """
        stages = self.models[mode].stages
        if len(stages) != 2 or not hasattr(stages[1], "predictProbability"):
            return None
        from pyspark.ml.linalg import Vectors
        cols = stages[0].getInputCols()
        return {s["signal_id"]: float(stages[1].predictProbability(Vectors.dense([s["features"][c] for c in cols]))[1])
                for s in batch}

    def _transform(self, mode, batch):
        pdf = pd.DataFrame([s["features"] for s in batch])[FEATURES].astype("float64")
        pdf["signal_id"] = [s["signal_id"] for s in batch]
        scored = (self.models[mode].transform(self.spark.createDataFrame(pdf))
                  .select("signal_id", vector_to_array("probability")[1].alias("p")).toPandas())
        return dict(zip(scored["signal_id"], scored["p"]))


class Sinks:
    def __init__(self, project, dataset, llm_model, llm_location, base_rates):
        from google.cloud import bigquery
        self.bq = bigquery.Client(project=project)
        self.table = lambda name: "%s.%s.%s" % (project, dataset, name)
        self.project = project
        self.llm_model = llm_model
        self.llm_location = llm_location
        self.base_rates = base_rates
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.genai = None

    def _insert(self, name, rows):
        """Streaming insert on a worker thread, so a slow write never delays the next micro-batch."""
        if rows:
            self.pool.submit(self._insert_now, name, rows)

    def _insert_now(self, name, rows):
        try:
            errors = self.bq.insert_rows_json(self.table(name), rows)
            if errors:
                print("BigQuery insert errors for %s: %s" % (name, errors[:2]), flush=True)
        except Exception as exc:
            print("BigQuery insert failed for %s: %r" % (name, exc), flush=True)

    def signals(self, signals):
        now = datetime.now(timezone.utc).isoformat()
        self._insert("signals", [{
            "signal_id": s["signal_id"], "inst": s["inst"], "mode": s["mode"], "bar_ts": s["bar_ts"],
            "dir": s["dir"], "etype": s["etype"], "wave": s["wave"], "entry_px": s["entry_px"], "atr": s["atr"],
            "prob": s["prob"], "threshold": s["threshold"], "take": s["take"], "model": s["model"],
            "features": json.dumps(s["features"]), "exchange_ms": s["exchange_ms"], "detect_ms": s["detect_ms"],
            "detected_at": now} for s in signals])
        for s in signals:
            if s.get("take"):                 # a note is written for the signals the model picks
                self.pool.submit(self._explain, dict(s))

    def outcomes(self, outcomes):
        now = datetime.now(timezone.utc).isoformat()
        self._insert("outcomes", [{k: o[k] for k in ("signal_id", "exit_ts", "exit_px", "exit_reason",
                                                     "bars_held", "gross_ret")} | {"written_at": now}
                                  for o in outcomes])

    def _explain(self, s):
        try:
            if self.genai is None:
                from google import genai
                self.genai = genai.Client(vertexai=True, project=self.project, location=self.llm_location)
            t0 = time.time()
            resp = self.genai.models.generate_content(model=self.llm_model, contents=explain_prompt(s, self.base_rates),
                                                      config=quick_answer())
            text = (resp.text or "").strip()
            self._insert_now("explanations", [{"signal_id": s["signal_id"], "text": text, "llm": self.llm_model,
                                               "llm_ms": int(1000 * (time.time() - t0)),
                                               "written_at": datetime.now(timezone.utc).isoformat()}])
        except Exception as exc:          # the explanation is best effort and never blocks detection
            print("explanation failed for %s: %r" % (s["signal_id"], exc), flush=True)


def quick_answer():
    """Two sentences from given facts need no long reasoning: ask the model for its fastest mode when the SDK has one."""
    try:
        from google.genai import types
        return types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL))
    except Exception:
        return None


def explain_prompt(s, base_rates):
    f = s["features"]
    side = "up (long)" if s["dir"] > 0 else "down (short)"
    age = int(round(max(0.0, 2.718281828 ** f["f_bars_in_run"] - 2)))
    kind = {"A": "a fast break through the 20-minute moving average",
            "X": "a close across the 20-minute moving average (not a fast one)",
            "B": "a new thrust after a pullback that held the 20-minute moving average",
            "H": "the move is still holding its side of the 20-minute moving average %d minutes after crossing it" % age,
            }[s["etype"]]
    execution = ("a resting stop order was touched while the minute was still open" if s["mode"] == "stop"
                 else "seen at the close of the one-minute bar")
    when = datetime.fromtimestamp(s["bar_ts"] / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    prior_minutes = int(round(max(0.0, 2.718281828 ** f["f_prior_run"] - 1)))
    facts = [
        "instrument: %s" % s["inst"], "time of the last finished bar: %s" % when, "direction: %s" % side,
        "pattern: %s (wave %d of the current run); %s" % (kind, s["wave"], execution),
        "one-minute ATR: %.1f basis points of price (%.2fx its 24-hour average)" % (f["f_natr_bps"], f["f_atr_rel"]),
        "minutes spent on the other side of the moving average before the break: %d" % prior_minutes,
        "volume of the last finished bar relative to the previous 20 minutes: %.1fx" % f["f_relvol1"],
        "4-hour price move in the signal direction, in standard deviations: %+.1f" % f["f_z240"],
        "24-hour price move in the signal direction, in standard deviations: %+.1f" % f["f_z1440"],
    ]
    if s.get("prob") is not None:
        facts.append("model probability that the move earns more than trading fees: %.0f%% (base rate %.0f%%, "
                     "trade threshold %.0f%%)" % (100 * s["prob"], 100 * base_rates.get(s["mode"], 0.0),
                                                   100 * s["threshold"]))
        facts.append("the probability is in the model's top tenth: %s" % ("yes" if s["take"] else "no"))
    return ("You write alert notes for a real-time Bitcoin trend monitor. Using only the facts below, explain "
            "in two short plain-English sentences (at most 45 words in total) what just happened and how large "
            "a move the model expects. Do not give investment advice and do not invent numbers.\n\n- "
            + "\n- ".join(facts))


# --------------------------------------------------------------------------- job
def read_json(spark, path):
    return json.loads("".join(r.value for r in spark.read.text(path, wholetext=True).collect()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--subscription", default="okx-candles-spark")
    ap.add_argument("--dataset", default="btc")
    ap.add_argument("--models", required=True, help="directory with <mode>/<model> MLlib pipelines")
    ap.add_argument("--config", required=True, help="JSON written by analysis/evaluate.py (model and threshold per mode)")
    ap.add_argument("--inst", default="BTC-USDT-SWAP")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--llm", default="gemini-3-flash-preview")
    ap.add_argument("--llm-location", default="global")
    ap.add_argument("--trigger", default="200 milliseconds")
    args = ap.parse_args()

    spark = SparkSession.builder.appName("btcx-stream").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.dataSource.register(PubSubSource)
    config = read_json(spark, args.config)
    scorer = Scorer(spark, args.models, config)
    sinks = Sinks(args.project, args.dataset, args.llm, args.llm_location,
                  {m: c.get("base_rate", 0.0) for m, c in config.get("modes", {}).items()})

    engine = LiveEngine()
    for inst in args.inst.split(","):
        history = fetch_recent(inst)
        closed = engine.bootstrap(inst, history)
        sinks.outcomes(closed)          # results of signals an earlier run of this job reported and could not close
        print("bootstrapped %s with %d candles up to %s; %d recent outcomes written, %d signals still open" % (
            inst, len(history), datetime.fromtimestamp(history["ts"].iloc[-1] / 1000, timezone.utc), len(closed),
            len(engine.open)), flush=True)
    stats = {"batches": 0, "messages": 0, "signals": 0, "engine_ms": 0.0}

    def on_batch(df, batch_id):
        rows = df.collect()
        if not rows:
            return
        msgs = [json.loads(r["data"]) for r in rows]
        t0 = time.time()
        signals, outcomes = engine.update(msgs)
        stats["engine_ms"] += 1000 * (time.time() - t0)
        if signals:
            scorer.score(signals)
            for s in signals:
                s["detect_ms"] = int(time.time() * 1000)
            sinks.signals(signals)
            for s in signals:
                print("SIGNAL %s prob=%s take=%s latency_ms=%d" % (
                    s["signal_id"], s["prob"], s["take"], s["detect_ms"] - s["exchange_ms"]), flush=True)
        sinks.outcomes(outcomes)
        stats["batches"] += 1
        stats["messages"] += len(msgs)
        stats["signals"] += len(signals)
        if stats["batches"] % 300 == 0:
            print("progress %s  full evaluations %d  mean engine ms %.1f" % (
                stats, engine.evaluations, stats["engine_ms"] / stats["batches"]), flush=True)

    stream = (spark.readStream.format("pubsub")
              .option("subscription", "projects/%s/subscriptions/%s" % (args.project, args.subscription)).load())
    query = (stream.writeStream.foreachBatch(on_batch).option("checkpointLocation", args.checkpoint)
             .trigger(processingTime=args.trigger).start())
    query.awaitTermination()


if __name__ == "__main__":
    main()
