#!/usr/bin/env bash
# The VM that runs the research-signal monitor (collector/okx_signals.py): paper trades of the lines in btcx/signals.py.
#   infra/signals.sh            create the VM, or restart it with the current code
#   infra/signals.sh status     what the monitor last reported
#   infra/signals.sh delete     remove the VM
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
SA="signals@${PROJECT}.iam.gserviceaccount.com"
VM=btcx-signals
STATE="${SIGNALS_STATE:-live}"
case "${1:-deploy}" in
  status)
    gcloud storage cat "gs://$BUCKET/$STATE/status.json" 2>/dev/null || echo "no status yet"
    echo; exit 0 ;;
  delete)
    gcloud compute instances delete "$VM" --zone "$ZONE" --quiet; exit 0 ;;
esac
if ! gcloud iam service-accounts describe "$SA" >/dev/null 2>&1; then
  gcloud iam service-accounts create signals --display-name "Research signal monitor"
  sleep 20          # a new service account takes a moment to become visible to IAM
fi
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member "serviceAccount:$SA" --role roles/storage.objectAdmin >/dev/null
(cd .. && rm -f /tmp/signals.zip && zip -q /tmp/signals.zip btcx/__init__.py btcx/setups.py btcx/signals.py collector/okx_signals.py)
gcloud storage cp /tmp/signals.zip "gs://$BUCKET/code/signals.zip"
META="bucket=$BUCKET,model=${SIGNALS_MODEL:-playbook/live/final},state=$STATE"
if gcloud compute instances describe "$VM" --zone "$ZONE" >/dev/null 2>&1; then
  gcloud compute instances add-metadata "$VM" --zone "$ZONE" --metadata "$META" --metadata-from-file startup-script=signals_startup.sh
  gcloud compute instances reset "$VM" --zone "$ZONE"          # re-runs the startup script with the new code; books stay on the disk
else
  gcloud compute instances create "$VM" --zone "$ZONE" --machine-type "${SIGNALS_MACHINE:-e2-small}" \
     --image-family debian-12 --image-project debian-cloud --boot-disk-size 10GB \
     --service-account "$SA" --scopes cloud-platform --metadata "$META" \
     --metadata-from-file startup-script=signals_startup.sh
fi
echo "monitor deployed; its state appears in gs://$BUCKET/$STATE/ after the warm-up (about 20 minutes on a new VM)"
