#!/usr/bin/env bash
# Single RTX 3090. Set NANOCHAT_TRAIN_PYTHON to the isolated torch 2.5.1+cu124 interpreter.
set -euo pipefail
visible=${CUDA_VISIBLE_DEVICES-0}
export CUDA_VISIBLE_DEVICES="${visible%%,*}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="${NANOCHAT_TRAIN_PYTHON:-${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python}"
exec "$python" -m scripts.launch_text 3090 "$@"
