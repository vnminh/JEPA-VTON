#!/usr/bin/env bash
# Usage: bash scripts/setup.sh [path/to/high-resolution-viton-zalando-dataset.zip]
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -r requirements.txt
if [ ! -d third_party/vjepa2 ]; then
  git clone --filter=blob:none https://github.com/facebookresearch/vjepa2 third_party/vjepa2
fi
git -C third_party/vjepa2 checkout -q 204698b45b3712590f06245fbfba32d3be539812
if [ -n "${1:-}" ] && [ ! -d data/viton-hd/train ]; then
  mkdir -p data/viton-hd
  # The test split is deliberately not extracted.
  unzip -q "$1" 'train/image/*' 'train/cloth/*' 'train/cloth-mask/*' 'train/agnostic-v3.2/*' \
    'train/image-densepose/*' 'train/image-parse-v3/*' -d data/viton-hd
fi
