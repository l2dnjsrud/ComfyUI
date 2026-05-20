#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export UV_CACHE_DIR="/Users/iwongyeong/AI/.uv-cache"
export PYTORCH_ENABLE_MPS_FALLBACK=1

cd "$ROOT_DIR"
/Users/iwongyeong/.local/bin/uv run python main.py \
  --enable-manager \
  --disable-dynamic-vram \
  --listen 127.0.0.1 \
  --port 8188
