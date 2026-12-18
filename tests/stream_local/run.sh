#!/usr/bin/env bash
# Local end-to-end run of the streaming job on replayed real candles (Spark 4, no cloud).
#   tests/stream_local/run.sh RAW_GLOB WORK_DIR
set -euo pipefail
RAW=${1:?raw candle glob}; WORK=${2:-/tmp/btcx_stream}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
rm -rf "$WORK"; mkdir -p "$WORK"
export PYTHONPATH="$ROOT/tests/stream_local/fakes:$ROOT" BTCX_FAKE_DIR="$WORK"
cd "$ROOT"
spark-submit --master 'local[2]' --conf spark.ui.enabled=false spark/build_events.py --input "$RAW" --output "$WORK/events" > "$WORK/build.log" 2>&1
spark-submit --master 'local[2]' --conf spark.ui.enabled=false spark/train_mllib.py --events "$WORK/events" --mode stop \
   --out "$WORK/models/stop" --val-start "${VAL_START:-2020-11-01}" --test-start "${TEST_START:-2021-02-01}" \
   --models gbt --gbt-iter 10 > "$WORK/train_stop.log" 2>&1
spark-submit --master 'local[2]' --conf spark.ui.enabled=false spark/train_mllib.py --events "$WORK/events" --mode trend \
   --out "$WORK/models/trend" --val-start "${VAL_START:-2020-11-01}" --test-start "${TEST_START:-2021-02-01}" \
   --models gbt --gbt-iter 10 > "$WORK/train_trend.log" 2>&1
echo '{"modes": {"stop": {"model": "gbt", "threshold": 0.2, "base_rate": 0.17}, "trend": {"model": "gbt", "threshold": 0.2, "base_rate": 0.15}}}' > "$WORK/models/live.json"
python tests/stream_local/make_replay.py "$RAW" "$WORK" "${REPLAY_BARS:-150}"
(timeout "${STREAM_SECONDS:-150}" spark-submit --master 'local[2]' --conf spark.ui.enabled=false spark/stream_score.py \
   --project test --models "$WORK/models" --config "$WORK/models/live.json" --checkpoint "$WORK/ckpt" \
   --trigger '500 milliseconds' > "$WORK/stream.log" 2>&1 || true)
python tests/stream_local/check.py "$RAW" "$WORK"
