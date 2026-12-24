#!/usr/bin/env bash
# Run from WSL. With no arguments this only checks the training plan and local inputs.
set -euo pipefail
# Bind one card before importing PyTorch. Respect an explicitly hidden GPU.
visible=${CUDA_VISIBLE_DEVICES-0}
export CUDA_VISIBLE_DEVICES="${visible%%,*}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="${NANOCHAT_TRAIN_PYTHON:-${NANOCHAT_4060_PYTHON:-${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python}}"
exec "$python" -m scripts.launch_text a800 "$@"
