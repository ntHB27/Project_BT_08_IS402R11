#!/bin/bash
# Azure VM "Custom data" script: on first boot installs Fed-LCCF and runs the central server
# as a systemd service on port 8000. Used for the region latency experiment (rubric 3.3).
# Paste the whole file into: Create VM -> Advanced -> Custom data (Ubuntu 24.04).
set -e
apt-get update -y
apt-get install -y python3-venv git
sudo -u azureuser bash -c '
  cd /home/azureuser
  git clone https://github.com/ntHB27/Project_BT_08_IS402R11.git app
  cd app
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt
'
cat > /etc/systemd/system/fedlccf-server.service <<'UNIT'
[Unit]
Description=Fed-LCCF Central Server (latency test)
After=network-online.target
Wants=network-online.target
[Service]
User=azureuser
WorkingDirectory=/home/azureuser/app
ExecStart=/home/azureuser/app/.venv/bin/python -m cloud_server.server --host 0.0.0.0 --port 8000
Restart=always
RestartSec=3
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now fedlccf-server
