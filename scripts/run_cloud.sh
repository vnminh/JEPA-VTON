#!/usr/bin/env bash
# One stage at a time, so every go/no-go decision of the plan stays with a person.
# Usage: bash scripts/run_cloud.sh {precompute|step0|overfit|step1|base|select|branch VARIANT SEED|eval VARIANT SEED|compare} [key=value ...]
set -euo pipefail
cd "$(dirname "$0")/.."
stage=$1; shift
case "$stage" in
  precompute) python scripts/precompute.py --set "$@" ;;
  step0) python scripts/check_setup.py --steps 100 --set "$@" ;;
  overfit) # 16 pairs: loss must collapse and the samples in runs/overfit must copy the garment
    python train.py --variant base --out runs/overfit --resume data.limit=16 train.steps=1000 train.save_every=500 "$@" ;;
  step1) python scripts/step1_toy.py --n 200 --out runs/step1 --set "$@" ;;
  base) python train.py --variant base --out runs/base --resume train.steps=10000 train.lr=1e-4 "$@" ;;
  select)
    python scripts/eval_attention.py --ckpt runs/base/last.pt --select 3 --out runs/base/blocks.json --set "$@"
    python scripts/eval_images.py --run runs/base --n 50 --set "$@" ;;
  branch)
    v=$1 s=$2; shift 2
    python train.py --variant "$v" --init runs/base/last.pt --blocks runs/base/blocks.json --out "runs/${v}_s$s" --resume \
      train.seed="$s" train.steps=4000 train.lr=1e-5 "$@" ;;
  eval)
    v=$1 s=$2; shift 2
    run="runs/${v}_s$s"
    python scripts/eval_attention.py --ckpt "$run/last.pt" --blocks runs/base/blocks.json --out "$run/pck.json" --set "$@"
    if [ -f annotations/points.json ]; then
      python scripts/eval_attention.py --ckpt "$run/last.pt" --blocks runs/base/blocks.json \
        --real annotations/points.json --out "$run/pck_real.json" --set "$@"
    fi
    python scripts/eval_images.py --run "$run" --set "$@" ;;
  compare)
    if [ -f annotations/groups.csv ]; then python scripts/compare.py --labels annotations/groups.csv --blind 20
    else python scripts/compare.py; fi ;;
  *) echo "unknown stage: $stage" >&2; exit 1 ;;
esac
