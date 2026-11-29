#!/usr/bin/env bash
set -euo pipefail

cd /root/workspace/lerobot

exec .venv/bin/lerobot-train \
  --config_path=configs/univtac/multitask/20261125_004.yaml \
  "$@"
