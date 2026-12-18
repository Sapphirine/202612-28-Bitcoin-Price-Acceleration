#!/usr/bin/env bash
# Copies the downloaded candle files to Cloud Storage and loads them into BigQuery.
#   infra/load_history.sh ~/e6893/data/raw
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
SRC=${1:?directory with *.csv.gz}
gcloud storage cp "$SRC"/${INST}_1m_*.csv.gz "gs://$BUCKET/raw/"
bq load --replace --source_format=CSV --skip_leading_rows=1 "$PROJECT:$DATASET.candles_1m_raw" \
   "gs://$BUCKET/raw/${INST}_1m_*.csv.gz" \
   ts:INT64,open:FLOAT64,high:FLOAT64,low:FLOAT64,close:FLOAT64,vol:FLOAT64,vol_ccy:FLOAT64,vol_quote:FLOAT64
bq query --nouse_legacy_sql "CREATE OR REPLACE TABLE \`$PROJECT.$DATASET.candles_1m\` CLUSTER BY inst, ts AS
  SELECT '$INST' AS inst, * FROM \`$PROJECT.$DATASET.candles_1m_raw\`"
bq query --nouse_legacy_sql --format=csv "SELECT COUNT(*) candles, TIMESTAMP_MILLIS(MIN(ts)) first_bar,
  TIMESTAMP_MILLIS(MAX(ts)) last_bar FROM \`$PROJECT.$DATASET.candles_1m\`"
