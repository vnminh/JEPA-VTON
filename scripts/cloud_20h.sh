#!/usr/bin/env bash
# The run of 24/12/2026 on one RTX 4090 48 GB. Same command again = resume. Only change HOURS to add more runs.
# Usage: HOURS=18 bash scripts/cloud_20h.sh
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
mkdir -p logs
exec python -u scripts/pipeline.py --hours "${HOURS:-18}" --base-steps 4000 --branch-steps 2800 --n 304 --unpaired 0 \
  --set model.repo=weights/flux2 model.compile=true model.gradient_checkpointing=false \
  train.batch=2 train.accum=4 data.workers=8 >> logs/pipeline.log 2>&1
