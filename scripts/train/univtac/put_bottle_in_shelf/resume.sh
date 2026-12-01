#!/usr/bin/env bash
set -euo pipefail

cd /root/workspace/lerobot

exec .venv/bin/lerobot-train \
  --config_path=outputs/train/univtac/put_bottle_in_shelf/20261129_003/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
