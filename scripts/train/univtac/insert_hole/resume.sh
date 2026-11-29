cd /root/workspace/lerobot

.venv/bin/lerobot-train \
  --config_path=outputs/train/univtac/insert_hole/20261126_012/checkpoints/last/pretrained_model/train_config.json \
  --resume=true \
  --steps=16000 \
  --save_freq=8000