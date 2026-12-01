#!/usr/bin/env bash
set -euo pipefail

cd /root/workspace/lerobot

exec .venv/bin/lerobot-train \
  --config_path=outputs/train/univtac/insert_tube/20261129_002/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
