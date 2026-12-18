"""Spark batch job: raw 1-minute candles -> trend events with features and outcomes.

The candle history is cut into calendar months. Every month is handed to one
pandas worker together with a look-back margin (so rolling indicators and the
run state are exact at the first bar of the month) and a short look-ahead
margin (so trades opened at the end of the month can be closed). The function
applied to each month is the same ``btcx.features.build_events`` that the
streaming job calls, which keeps batch and live features identical.

    spark-submit --py-files btcx.zip spark/build_events.py \
        --input 'gs://BUCKET/raw/*.csv.gz' --output gs://BUCKET/events --inst BTC-USDT-SWAP
"""
import argparse
import time
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from btcx.config import DEFAULT, MINUTE_MS, PRESETS, RAW_COLUMNS
from btcx.features import FEATURES, build_events

LOOKBACK_BARS = 3000        # warm-up (1700) plus room for the run state to settle
OUTCOME_COLUMNS = [
    ("ts", T.LongType()), ("dir", T.IntegerType()), ("etype", T.StringType()), ("wave", T.IntegerType()),
    ("level", T.DoubleType()), ("entry_px", T.DoubleType()), ("exit_px", T.DoubleType()),
    ("exit_ts", T.LongType()), ("closed", T.IntegerType()), ("exit_reason", T.StringType()),
    ("bars_held", T.IntegerType()), ("gross_ret", T.DoubleType()), ("mfe_atr", T.DoubleType()),
    ("mae_atr", T.DoubleType()), ("tb30", T.DoubleType()), ("atr_at_signal", T.DoubleType()),
]


def output_schema():
    fields = [T.StructField("inst", T.StringType()), T.StructField("mode", T.StringType()),
              T.StructField("chunk", T.LongType())]
    fields += [T.StructField(name, dtype) for name, dtype in OUTCOME_COLUMNS]
    fields += [T.StructField(name, T.DoubleType()) for name in FEATURES]
    return T.StructType(fields)


def make_chunk_fn(inst, modes):
    columns = [f.name for f in output_schema().fields]

    def process(pdf):
        chunk_start = int(pdf["chunk"].iloc[0])
        chunk_end = int(pdf["chunk_end"].iloc[0])
        raw = pdf[RAW_COLUMNS]
        parts = []
        for mode in modes:
            ev, _ = build_events(raw, PRESETS[mode])
            ev = ev[(ev["ts"] >= chunk_start) & (ev["ts"] < chunk_end)].copy()
            ev["inst"], ev["mode"], ev["chunk"] = inst, mode, chunk_start
            parts.append(ev)
        out = pd.concat(parts, ignore_index=True)
        for name, dtype in OUTCOME_COLUMNS:
            if isinstance(dtype, (T.IntegerType, T.LongType)):
                out[name] = out[name].astype("int64" if isinstance(dtype, T.LongType) else "int32")
            elif isinstance(dtype, T.StringType):
                out[name] = out[name].astype(object)        # plain str objects for Arrow
        for name in ("inst", "mode"):
            out[name] = out[name].astype(object)
        out[FEATURES] = out[FEATURES].astype("float64")
        return out[columns]

    return process


def with_chunks(raw, lookahead_bars):
    """Tag every candle with the month(s) that need it: its own, the next (look-back) and the previous (look-ahead)."""
    ts_col = F.timestamp_millis(F.col("ts")) if hasattr(F, "timestamp_millis") else (F.col("ts") / 1000).cast("timestamp")
    month = F.date_trunc("month", ts_col)
    ms = lambda c: (F.unix_timestamp(c) * 1000).cast("long")
    start, nxt, prev = ms(month), ms(F.add_months(month, 1)), ms(F.add_months(month, -1))
    own = F.struct(start.alias("chunk"), nxt.alias("chunk_end"))
    ahead = F.when(F.col("ts") >= nxt - LOOKBACK_BARS * MINUTE_MS,
                   F.struct(nxt.alias("chunk"), ms(F.add_months(month, 2)).alias("chunk_end")))
    behind = F.when(F.col("ts") < start + lookahead_bars * MINUTE_MS,
                    F.struct(prev.alias("chunk"), start.alias("chunk_end")))
    tagged = raw.withColumn("c", F.explode(F.array(own, ahead, behind))).where(F.col("c").isNotNull())
    return tagged.select(*RAW_COLUMNS, F.col("c.chunk").alias("chunk"), F.col("c.chunk_end").alias("chunk_end"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="glob of raw candle CSV files")
    ap.add_argument("--output", required=True, help="directory for the events Parquet data set")
    ap.add_argument("--inst", default="BTC-USDT-SWAP")
    ap.add_argument("--modes", default="stop,trend", help="candidate sets to build (names in btcx.config.PRESETS)")
    args = ap.parse_args()

    spark = SparkSession.builder.appName("btcx-build-events").getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", "20000")
    schema = T.StructType([T.StructField("ts", T.LongType())] +
                          [T.StructField(c, T.DoubleType()) for c in RAW_COLUMNS[1:]])
    t0 = time.time()
    raw = spark.read.csv(args.input, header=True, schema=schema).dropDuplicates(["ts"])
    n_raw = raw.count()

    tagged = with_chunks(raw, DEFAULT.max_hold + 5)
    n_chunks = tagged.select("chunk").distinct().count()
    events = (tagged.repartition(n_chunks, "chunk").groupBy("chunk")
              .applyInPandas(make_chunk_fn(args.inst, args.modes.split(",")), schema=output_schema())
              .withColumn("year", F.year((F.col("ts") / 1000).cast("timestamp"))))
    events.write.mode("overwrite").partitionBy("mode", "year").parquet(args.output)

    ev = spark.read.parquet(args.output)
    print("raw candles: %d   month chunks: %d   events: %d   seconds: %.0f" % (
        n_raw, n_chunks, ev.count(), time.time() - t0))
    (ev.where("closed = 1").groupBy("mode", "year", "etype")
       .agg(F.count("*").alias("events"),
            F.round(F.avg((F.col("gross_ret") > 0).cast("double")), 3).alias("win_rate_gross"),
            F.round(1e4 * F.avg("gross_ret"), 2).alias("mean_gross_bps"),
            F.round(F.avg((F.col("tb30") > 0).cast("double")), 3).alias("tb30_win"),
            F.round(F.avg("bars_held"), 1).alias("avg_bars"))
       .orderBy("mode", "year", "etype").show(100, truncate=False))
    spark.stop()


if __name__ == "__main__":
    main()
