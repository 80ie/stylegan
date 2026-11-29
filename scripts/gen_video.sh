#!/bin/bash
set -euo pipefail
cd ~/projects/stylegan/stylegan3

LABEL=hands
KIMG=001400
SEEDS=0-10
TRUNC=0.65
WFRAMES=120
RUN=hands_256/00001-stylegan3-t-hands_256-gpus2-batch32-gamma2

.venv/bin/python gen_video.py \
  --network="runs/${RUN}/network-snapshot-${KIMG}.pkl" \
  --output="~/pictures/cv/sg3_${LABEL}${KIMG}_${SEEDS}s_${TRUNC}t_${WFRAMES}w.mp4" \
  --seeds="${SEEDS}" \
  --grid=1x1 \
  --trunc="${TRUNC}" \
  --w-frames="${WFRAMES}"
