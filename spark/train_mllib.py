"""Spark MLlib models that predict whether a breakout follows through.

Label: the trade made by the rule (entry at the signal, exit when the close
crosses back through the MA20) earns more than the round-trip taker fee.
Split by time: train on everything before --val-start, pick the trading
threshold on the validation period, report on the test period, which no step
of the fit has seen.

    spark-submit --py-files btcx.zip spark/train_mllib.py \
        --events gs://BUCKET/events --mode stop --out gs://BUCKET/models/stop
"""
import argparse
import json
import time
from datetime import datetime, timezone

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from btcx.config import DEFAULT
from btcx.features import FEATURES

KEEP = ["inst", "mode", "ts", "year", "dir", "etype", "wave", "entry_px", "exit_ts", "bars_held",
        "gross_ret", "mfe_atr", "mae_atr", "tb30", "split", "label",
        "f_natr_bps", "f_atr_rel", "f_trend60", "f_z240", "f_z1440", "f_prior_run", "f_relvol1", "f_hour_sin",
        "f_hour_cos", "f_er120"]


def to_ms(day):
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def load(spark, path, mode, label_ret, val_start, test_start):
    ev = spark.read.parquet(path).where((F.col("mode") == mode) & (F.col("closed") == 1))
    ev = ev.na.fill(0.0, FEATURES)
    ev = ev.withColumn("label", (F.col("gross_ret") > label_ret).cast("double"))
    split = (F.when(F.col("ts") < to_ms(val_start), "train")
              .when(F.col("ts") < to_ms(test_start), "val")
              .otherwise("test"))
    return ev.withColumn("split", split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="stop")
    ap.add_argument("--label-bps", type=float, default=1e4 * 2 * DEFAULT.fee_taker)
    ap.add_argument("--val-start", default="2025-01-01", help="first day (UTC) of the validation period")
    ap.add_argument("--test-start", default="2026-01-01", help="first day (UTC) of the test period")
    ap.add_argument("--gbt-iter", type=int, default=150)
    ap.add_argument("--models", default="lr,rf,gbt")
    args = ap.parse_args()

    spark = SparkSession.builder.appName("btcx-train-%s" % args.mode).getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    data = load(spark, args.events, args.mode, args.label_bps / 1e4, args.val_start, args.test_start).cache()
    counts = {r["split"]: (r["n"], r["pos"]) for r in
              data.groupBy("split").agg(F.count("*").alias("n"), F.avg("label").alias("pos")).collect()}
    print("events per split (n, positive rate):", counts)
    train = data.where("split = 'train'")

    assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    estimators = {
        "lr": [StandardScaler(inputCol="features", outputCol="scaled", withMean=True),
               LogisticRegression(featuresCol="scaled", maxIter=100, regParam=0.01, elasticNetParam=0.0)],
        "rf": [RandomForestClassifier(numTrees=200, maxDepth=8, minInstancesPerNode=50,
                                      featureSubsetStrategy="sqrt", subsamplingRate=0.5, seed=42)],
        "gbt": [GBTClassifier(maxIter=args.gbt_iter, maxDepth=5, stepSize=0.05, subsamplingRate=0.7,
                              minInstancesPerNode=100, featureSubsetStrategy="sqrt", seed=42)],
    }
    evaluator = BinaryClassificationEvaluator(rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    report = {"mode": args.mode, "label_bps": args.label_bps, "val_start": args.val_start,
              "test_start": args.test_start, "splits": counts, "models": {}}
    scored = data.select(*KEEP)
    for name in args.models.split(","):
        t0 = time.time()
        model = Pipeline(stages=[assembler] + estimators[name]).fit(train)
        pred = model.transform(data)
        auc = {s: round(evaluator.evaluate(pred.where(F.col("split") == s)), 4) for s in ("train", "val", "test")}
        report["models"][name] = {"auc": auc, "fit_seconds": round(time.time() - t0, 1)}
        print(name, report["models"][name])
        model.write().overwrite().save("%s/%s" % (args.out, name))
        prob = pred.select("ts", "dir", "etype", "wave", vector_to_array("probability")[1].alias("p_" + name))
        scored = scored.join(prob, ["ts", "dir", "etype", "wave"])
        if name in ("gbt", "rf"):
            imp = model.stages[-1].featureImportances.toArray()
            ranked = sorted(zip(FEATURES, (float(x) for x in imp)), key=lambda kv: -kv[1])
            report["models"][name]["importance"] = ranked

    scored.coalesce(4).write.mode("overwrite").parquet("%s/predictions" % args.out)
    spark.createDataFrame([(json.dumps(report),)], ["json"]).coalesce(1).write.mode("overwrite").text(
        "%s/report" % args.out)
    print(json.dumps({k: v["auc"] for k, v in report["models"].items()}))
    spark.stop()


if __name__ == "__main__":
    main()
