#!/bin/bash
# Dataproc initialization action: make the Python packages used by the jobs available to PySpark.
# Never fails the cluster creation; the outcome is written to the bucket for inspection.
exec > /var/log/btcx_init.log 2>&1
set -x
BUCKET=$(/usr/share/google/get_metadata_value attributes/btcx-bucket)
PKGS="pandas pyarrow numpy google-cloud-pubsub google-cloud-bigquery google-genai"
source /etc/spark/conf/spark-env.sh 2>/dev/null || true
PY=${PYSPARK_PYTHON:-$(command -v python3)}
echo "pyspark python: $PY"; $PY --version
if ! $PY -c "import pandas, pyarrow, numpy, google.cloud.pubsub_v1, google.cloud.bigquery, google.genai" 2>/dev/null; then
  $PY -m pip install --quiet $PKGS || $PY -m pip install --quiet --break-system-packages $PKGS || \
    { $PY -m ensurepip && $PY -m pip install --quiet $PKGS; } || true
fi
$PY -c "import pandas, pyarrow, numpy, google.cloud.pubsub_v1, google.cloud.bigquery, google.genai; print('python deps ok', pandas.__version__, pyarrow.__version__, numpy.__version__)"
EXTRA=$(/usr/share/google/get_metadata_value attributes/btcx-extra-import || true)     # e.g. "torch sklearn" on the GPU cluster
for mod in $EXTRA; do
  pkg=$mod; [ "$mod" = "sklearn" ] && pkg=scikit-learn
  $PY -c "import $mod" 2>/dev/null || $PY -m pip install --quiet "$pkg" || $PY -m pip install --quiet --break-system-packages "$pkg" || true
  $PY -c "import $mod; print('$mod', $mod.__version__)"
done
nvidia-smi || true
$PY -c "import torch; print('cuda available:', torch.cuda.is_available())" || true
command -v pixi && pixi --version
gsutil cp /var/log/btcx_init.log "gs://${BUCKET}/logs/init-$(hostname).log" || gcloud storage cp /var/log/btcx_init.log "gs://${BUCKET}/logs/init-$(hostname).log" || true
exit 0
