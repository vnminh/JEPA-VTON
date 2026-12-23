#!/usr/bin/env bash
# Whole pipeline with a tiny random DiT on real images (fits in 4 GB). Needs data/smoke, see README.
# Usage: bash scripts/smoke.sh {precompute|base|branch VARIANT|eval VARIANT|compare}
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
read -ra O < scripts/smoke_overrides.txt
R=runs/smoke
case "$1" in
  precompute) $PY scripts/precompute.py --batch 2 --vae-dtype bfloat16 --set "${O[@]}" ;;
  base)
    $PY train.py --variant base --out $R/base "${O[@]}" train.steps=60 train.lr=1e-3 train.val_every=30
    $PY scripts/eval_attention.py --ckpt $R/base/last.pt --select 2 --select-n 6 --out $R/base/blocks.json --set "${O[@]}" ;;
  branch)
    $PY train.py --variant "$2" --init $R/base/last.pt --blocks $R/base/blocks.json --out "$R/$2_s1" \
      "${O[@]}" train.steps=20 train.lr=1e-4 train.val_every=20 ;;
  eval)
    $PY scripts/eval_attention.py --ckpt "$R/$2_s1/last.pt" --blocks $R/base/blocks.json --n 6 --out "$R/$2_s1/pck.json" --set "${O[@]}"
    $PY scripts/eval_images.py --run "$R/$2_s1" --n 6 --batch 2 --set "${O[@]}" ;;
  compare) $PY scripts/compare.py --runs $R ;;
esac
