#!/bin/bash
# Startup script of the collector VM: installs the collector once and keeps it running under systemd.
set -euo pipefail
md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1"; }
PROJECT=$(md project/project-id)
BUCKET=$(md instance/attributes/bucket)
TOPIC=$(md instance/attributes/topic)
INST=$(md instance/attributes/inst)
if [ ! -x /opt/collector/venv/bin/python ]; then
  apt-get update -y
  apt-get install -y python3-venv
  mkdir -p /opt/collector
  python3 -m venv /opt/collector/venv
  /opt/collector/venv/bin/pip install --quiet websockets google-cloud-pubsub
fi
gsutil cp "gs://${BUCKET}/code/okx_stream.py" /opt/collector/okx_stream.py
cat > /etc/systemd/system/okx-collector.service <<UNIT
[Unit]
Description=OKX candle collector to Pub/Sub
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=/opt/collector/venv/bin/python /opt/collector/okx_stream.py --project ${PROJECT} --topic ${TOPIC} --inst ${INST}
Restart=always
RestartSec=3
User=nobody

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable okx-collector
systemctl restart okx-collector
