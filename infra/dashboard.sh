#!/usr/bin/env bash
# Builds and deploys the dashboard to Cloud Run.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
SA="dashboard@${PROJECT}.iam.gserviceaccount.com"
if ! gcloud iam service-accounts describe "$SA" >/dev/null 2>&1; then
  gcloud iam service-accounts create dashboard --display-name "Trend monitor dashboard"
  sleep 20          # a new service account takes a moment to become visible to IAM
fi
for role in roles/bigquery.dataViewer roles/bigquery.jobUser roles/aiplatform.user; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$SA" --role "$role" --condition None >/dev/null
done
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$SA" --role roles/storage.objectViewer >/dev/null
gcloud run deploy btcx-dashboard --source ../dashboard --region "$REGION" --service-account "$SA" \
   --allow-unauthenticated --memory 512Mi --cpu 1 --min-instances 0 --max-instances 2 --concurrency 40 \
   --set-env-vars "PROJECT=$PROJECT,DATASET=$DATASET,INST=$INST,BUCKET=$BUCKET" --quiet
gcloud run services describe btcx-dashboard --region "$REGION" --format 'value(status.url)'
