"""Compact export of the model predictions for the evaluation scripts.

The predictions data set of a mode holds every event with the three model probabilities. The evaluation only
needs the validation and test periods and a handful of columns, small enough to keep next to the code.

    spark-submit spark/export_eval.py --models gs://BUCKET/models --modes stop,trend --out gs://BUCKET/export
"""
import argparse

from pyspark.sql import SparkSession

COLUMNS = ["mode", "ts", "dir", "etype", "wave", "split", "label", "gross_ret", "bars_held", "exit_ts", "entry_px",
           "mfe_atr", "mae_atr", "tb30", "f_natr_bps", "p_lr", "p_rf", "p_gbt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--modes", default="stop,trend")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    spark = SparkSession.builder.appName("btcx-export-eval").getOrCreate()
    for mode in args.modes.split(","):
        pred = spark.read.parquet("%s/%s/predictions" % (args.models, mode))
        out = pred.where("split in ('val', 'test')").select(*COLUMNS)
        out.coalesce(1).write.mode("overwrite").parquet("%s/%s/predictions" % (args.out, mode))
        (spark.read.text("%s/%s/report" % (args.models, mode)).coalesce(1)
              .write.mode("overwrite").text("%s/%s/report" % (args.out, mode)))
        print(mode, "rows exported:", out.count())
    spark.stop()


if __name__ == "__main__":
    main()
