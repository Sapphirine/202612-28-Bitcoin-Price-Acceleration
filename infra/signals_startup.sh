#!/bin/bash
# Startup script of the monitor VM: installs the monitor once and keeps it running under systemd.
set -euo pipefail
md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1"; }
BUCKET=$(md instance/attributes/bucket)
MODEL=$(md instance/attributes/model)
STATE=$(md instance/attributes/state)
if [ ! -x /opt/signals/venv/bin/python ] || ! /opt/signals/venv/bin/python -c "import lightgbm, pandas, google.cloud.storage" 2>/dev/null; then
  apt-get update -y
  apt-get install -y python3-venv unzip libgomp1
  mkdir -p /opt/signals
  python3 -m venv /opt/signals/venv
  /opt/signals/venv/bin/pip install --quiet numpy pandas lightgbm google-cloud-storage
fi
mkdir -p /var/lib/btcx-signals
chown -R nobody:nogroup /var/lib/btcx-signals
gsutil cp "gs://${BUCKET}/code/signals.zip" /tmp/signals.zip
rm -rf /opt/signals/btcx /opt/signals/collector
unzip -qo /tmp/signals.zip -d /opt/signals
cat > /etc/systemd/system/btcx-signals.service <<UNIT
[Unit]
Description=Research signal monitor (paper trades)
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=/opt/signals/venv/bin/python /opt/signals/collector/okx_signals.py --bucket ${BUCKET} --model ${MODEL} --state ${STATE} --work /var/lib/btcx-signals
Restart=always
RestartSec=15
User=nobody

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable btcx-signals
systemctl restart btcx-signals
