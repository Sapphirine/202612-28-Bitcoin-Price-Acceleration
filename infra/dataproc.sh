#!/usr/bin/env bash
# Dataproc helper.
#   infra/dataproc.sh create-batch     3-node cluster for the batch jobs (deletes itself after 90 idle minutes)
#   infra/dataproc.sh create-stream    single-node cluster for the streaming job (deletes itself after 14 days)
#   infra/dataproc.sh create-gpu       single-node cluster with one GPU (L4, else T4) for the PyTorch models (deletes itself after 30 idle minutes)
#   infra/dataproc.sh seq-stop|seq-trend|candle-gpt    PyTorch training on the GPU cluster
#   infra/dataproc.sh create-big       one large-memory node for the second-level study (deletes itself after 60 idle minutes)
#   infra/dataproc.sh seconds [flags]  the second-level study on the tick history in gs://BUCKET/ticks
#   infra/dataproc.sh minute-bars --inst A,B   one-minute bars of other instruments from the tick archive
#   infra/dataproc.sh playbook --inst BTC,ETH  the multi-scale playbook on several instruments (PLAYBOOK_RUN names the output folder)
#   infra/dataproc.sh code             upload the job code to the bucket
#   infra/dataproc.sh build|train-stop|train-trend|export|stream    submit a job
#   infra/dataproc.sh delete NAME
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
CODE="gs://$BUCKET/code"
IMAGE="${IMAGE:-3.0-debian13}"
common=(--region "$REGION" --zone "$ZONE" --image-version "$IMAGE" --scopes cloud-platform
        --metadata "btcx-bucket=$BUCKET" --initialization-actions "$CODE/dataproc_init.sh"
        --initialization-action-timeout 10m --bucket "$BUCKET")
upload_code() {
  (cd .. && rm -f /tmp/btcx.zip && zip -qr /tmp/btcx.zip btcx analysis collector models -x '*__pycache__*')
  gcloud storage cp /tmp/btcx.zip ../spark/*.py ../models/*.py dataproc_init.sh "$CODE/"
}
GPU_REGION=$(cat .gpu_region 2> /dev/null || echo "$REGION")     # the GPU cluster lives where a GPU was in stock
SUBMIT_FLAGS=()
submit() {   # submit CLUSTER SCRIPT [args...]
  local cluster=$1 script=$2 region=$REGION; shift 2
  [[ $cluster == *-gpu ]] && region=$GPU_REGION
  gcloud dataproc jobs submit pyspark "$CODE/$script" --cluster "$cluster" --region "$region" \
     --py-files "$CODE/btcx.zip" ${SUBMIT_FLAGS[@]+"${SUBMIT_FLAGS[@]}"} -- "$@"
}
case "${1:?command}" in
  code) upload_code ;;
  create-batch)
    upload_code
    gcloud dataproc clusters create "$CLUSTER" "${common[@]}" --master-machine-type n2-standard-4 \
       --worker-machine-type n2-standard-4 --num-workers 2 --master-boot-disk-size 60 --worker-boot-disk-size 60 \
       --max-idle 90m ;;
  create-stream)
    upload_code
    # the streaming job loads its first candles from the exchange, so this cluster needs an external address
    gcloud dataproc clusters create "$CLUSTER-stream" "${common[@]}" --single-node --public-ip-address \
       --master-machine-type e2-standard-4 --master-boot-disk-size 40 --max-age 14d ;;
  create-gpu)
    upload_code
    # GPU capacity comes and goes by zone. A plain VM fails within seconds when a zone is out of stock, a
    # cluster only after ten minutes, so probe each zone with a throwaway VM first. Prefer an L4 in any
    # zone, then fall back to a T4. The region that worked is remembered in infra/.gpu_region.
    for r in "$REGION" "$GPU_REGION"; do
      gcloud dataproc clusters delete "$CLUSTER-gpu" --region "$r" --quiet > /dev/null 2>&1 || true
    done
    tries=("g2-standard-8 nvidia-l4" "n1-standard-8 nvidia-tesla-t4")
    zones=${GPU_ZONES:-us-east1-c us-east1-d us-east1-b us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-west1-a us-west1-b us-west4-a us-west4-c us-central1-f us-east4-b us-west2-b us-west2-c us-west3-b northamerica-northeast1-b northamerica-northeast1-c europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c europe-west1-d europe-west2-a europe-west2-b europe-west3-b asia-east1-a asia-east1-b asia-east1-c asia-northeast1-a asia-northeast1-c asia-southeast1-a asia-southeast1-b asia-southeast1-c asia-south1-a asia-south1-b australia-southeast1-a australia-southeast1-c southamerica-east1-c}
    for t in "${tries[@]}"; do
      read -r machine gpu <<< "$t"
      acc=(); [[ $machine == g2-* ]] || acc=(--accelerator "type=$gpu,count=1")
      for z in $zones; do
        if ! err=$(gcloud compute instances create "$CLUSTER-gpu-probe" --zone "$z" --machine-type "$machine" \
              ${acc[@]+"${acc[@]}"} --maintenance-policy TERMINATE --boot-disk-size 10 --image-family debian-12 \
              --image-project debian-cloud 2>&1 > /dev/null); then
          echo "no $gpu in $z: $(echo "$err" | grep -oE 'ZONE_RESOURCE_POOL_EXHAUSTED|QUOTA_EXCEEDED|Quota [^.]*|does not exist[^.]*|[Ii]nvalid value[^.]*|not (found|supported|available)[^.]*' | head -1)"
          continue
        fi
        gcloud compute instances delete "$CLUSTER-gpu-probe" --zone "$z" --quiet > /dev/null 2>&1
        sleep 20
        region=${z%-*}
        if gcloud dataproc clusters create "$CLUSTER-gpu" --region "$region" --zone "$z" --image-version "${GPU_IMAGE:-3.0-ml-ubuntu24}" \
             --scopes cloud-platform --bucket "$BUCKET" --single-node --master-machine-type "$machine" \
             --master-accelerator "type=$gpu,count=1" --master-boot-disk-size 100 --max-idle 30m \
             --metadata "btcx-bucket=$BUCKET,btcx-extra-import=torch sklearn" \
             --initialization-actions "$CODE/dataproc_init.sh" --initialization-action-timeout 20m; then
          echo "$region" > .gpu_region
          echo "GPU cluster created in $z ($gpu)"; exit 0
        fi
        gcloud dataproc clusters delete "$CLUSTER-gpu" --region "$region" --quiet > /dev/null 2>&1 || true
      done
    done
    echo "no zone had GPU capacity"; exit 1 ;;
  create-big)
    upload_code
    # features for five years of seconds are held in memory at once; 16 cores for the outcome scans and the trees.
    # The node installs lightgbm and numba from PyPI when it starts, so it needs an external address.
    gcloud dataproc clusters create "$CLUSTER-big" "${common[@]}" --single-node --public-ip-address \
       --master-machine-type "${BIG_MACHINE:-n2-highmem-16}" \
       --master-boot-disk-type pd-balanced --master-boot-disk-size "${BIG_DISK:-180}" --max-idle 60m \
       --metadata "btcx-bucket=$BUCKET,btcx-extra-import=lightgbm numba sklearn" ;;
  seconds)
    shift
    SUBMIT_FLAGS=(--async)
    submit "$CLUSTER-big" seconds_job.py --ticks "gs://$BUCKET/ticks" --out "gs://$BUCKET/seconds/${SECONDS_RUN:-5y}" "$@" ;;
  minute-bars)
    # one-minute bars for other instruments, from the tick archive; runs on the large node next to the other jobs
    shift
    SUBMIT_FLAGS=(--async)
    submit "$CLUSTER-big" minute_bars_job.py --out "gs://$BUCKET/minute" --end "${END_DAY:-2026-12-07}" "$@" ;;
  playbook)
    # the multi-scale playbook on several instruments; waits for their minute bars
    shift
    SUBMIT_FLAGS=(--async)
    submit "$CLUSTER-big" playbook_job.py --minute "gs://$BUCKET/minute" --out "gs://$BUCKET/playbook/${PLAYBOOK_RUN:-all}" "$@" ;;
  seq-stop|seq-trend)
    mode=${1#seq-}
    submit "$CLUSTER-gpu" train_seq.py --raw "gs://$BUCKET/raw/*.csv.gz" --mode "$mode" --out "gs://$BUCKET/seq/$mode" \
       --epochs 14 --patience 4 ;;
  candle-gpt)
    submit "$CLUSTER-gpu" candle_gpt.py --raw "gs://$BUCKET/raw/*.csv.gz" --out "gs://$BUCKET/candle_gpt" --steps 12000 ;;
  build)
    submit "$CLUSTER" build_events.py --input "gs://$BUCKET/raw/*.csv.gz" --output "gs://$BUCKET/events" --inst "$INST" ;;
  train-stop|train-trend)
    mode=${1#train-}
    submit "$CLUSTER" train_mllib.py --events "gs://$BUCKET/events" --mode "$mode" --out "gs://$BUCKET/models/$mode" ;;
  export)
    submit "$CLUSTER" export_eval.py --models "gs://$BUCKET/models" --out "gs://$BUCKET/export" ;;
  stream)
    gcloud storage cp ../results/live.json "gs://$BUCKET/models/live.json"      # model and threshold per candidate set
    SUBMIT_FLAGS=(--async --max-failures-per-hour 3)
    submit "$CLUSTER-stream" stream_score.py --project "$PROJECT" --subscription "$SUB_SPARK" --dataset "$DATASET" \
       --models "gs://$BUCKET/models" --config "gs://$BUCKET/models/live.json" --inst "$INST" \
       --checkpoint "file:///var/tmp/btcx-checkpoints/stream-$(date +%Y%m%d-%H%M%S)" ;;   # local disk of the single node: a commit per batch must be fast
  delete)
    region=$REGION; [[ ${2:?cluster name} == *-gpu ]] && region=$GPU_REGION
    gcloud dataproc clusters delete "$2" --region "$region" --quiet ;;
  *) echo "unknown command $1"; exit 1 ;;
esac
