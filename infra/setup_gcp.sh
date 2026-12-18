#!/usr/bin/env bash
# Creates the storage, messaging and collector resources. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
gcloud config set project "$PROJECT" >/dev/null

echo "== bucket"
gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://$BUCKET" --location "$REGION" --uniform-bucket-level-access

echo "== BigQuery"
bq --location="$REGION" mk -f --dataset "$PROJECT:$DATASET" >/dev/null
bq show "$PROJECT:$DATASET.candle_updates" >/dev/null 2>&1 || \
  bq mk --table --time_partitioning_field publish_time --time_partitioning_type DAY \
     --clustering_fields inst,ts "$PROJECT:$DATASET.candle_updates" schema_candle_updates.json
bq show "$PROJECT:$DATASET.signals" >/dev/null 2>&1 || \
  bq mk --table --time_partitioning_field detected_at --time_partitioning_type DAY \
     "$PROJECT:$DATASET.signals" schema_signals.json
bq show "$PROJECT:$DATASET.outcomes" >/dev/null 2>&1 || bq mk --table "$PROJECT:$DATASET.outcomes" schema_outcomes.json
bq show "$PROJECT:$DATASET.explanations" >/dev/null 2>&1 || bq mk --table "$PROJECT:$DATASET.explanations" schema_explanations.json

echo "== Pub/Sub"
gcloud pubsub topics describe "$TOPIC" >/dev/null 2>&1 || gcloud pubsub topics create "$TOPIC"
gcloud pubsub subscriptions describe "$SUB_SPARK" >/dev/null 2>&1 || \
  gcloud pubsub subscriptions create "$SUB_SPARK" --topic "$TOPIC" --ack-deadline 30 \
     --message-retention-duration 1h --expiration-period never
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
PUBSUB_AGENT="service-${PROJECT_NUMBER}@gcp-sa-pubsub.iam.gserviceaccount.com"
bq add-iam-policy-binding --member "serviceAccount:${PUBSUB_AGENT}" --role roles/bigquery.dataEditor \
   "$PROJECT:$DATASET.candle_updates" >/dev/null
gcloud pubsub subscriptions describe "$SUB_BQ" >/dev/null 2>&1 || \
  gcloud pubsub subscriptions create "$SUB_BQ" --topic "$TOPIC" --expiration-period never \
     --bigquery-table "$PROJECT:$DATASET.candle_updates" --use-table-schema --write-metadata

echo "== collector VM"
gcloud iam service-accounts describe "$COLLECTOR_SA" >/dev/null 2>&1 || \
  gcloud iam service-accounts create collector --display-name "OKX candle collector"
for role in roles/pubsub.publisher roles/logging.logWriter; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:${COLLECTOR_SA}" \
     --role "$role" --condition None >/dev/null
done
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:${COLLECTOR_SA}" \
   --role roles/storage.objectViewer >/dev/null
gcloud storage cp ../collector/okx_stream.py "gs://$BUCKET/code/okx_stream.py"
if gcloud compute instances describe okx-collector --zone "$ZONE" >/dev/null 2>&1; then
  gcloud compute instances reset okx-collector --zone "$ZONE"      # re-runs the startup script with the new code
else
  gcloud compute instances create okx-collector --zone "$ZONE" --machine-type e2-micro \
     --image-family debian-12 --image-project debian-cloud --boot-disk-size 10GB \
     --service-account "$COLLECTOR_SA" --scopes cloud-platform \
     --metadata "bucket=$BUCKET,topic=$TOPIC,inst=$INST" \
     --metadata-from-file startup-script=collector_startup.sh
fi
echo "setup done"
