#!/usr/bin/env bash
# Shared single-card A100/A800 launcher. Select the card explicitly for plan-only runs.
set -euo pipefail
case ${1:-} in
    a100|a800) gpu=$1; shift ;;
    *) echo "Usage: bash runs/a100a800.sh {a100|a800} [launch options]" >&2; exit 2 ;;
esac
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
if [[ ${1:-} == --distributed-base ]]; then
    shift
    source runs/ampere_base.sh
    nanochat_ampere_base "$gpu" "$@"
    exit
fi
visible=${CUDA_VISIBLE_DEVICES-0}
export CUDA_VISIBLE_DEVICES="${visible%%,*}"
python="${NANOCHAT_TRAIN_PYTHON:-${NANOCHAT_4060_PYTHON:-${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python}}"
case ${1:-} in
    --muon-audit)
        [[ $gpu == a800 ]] || { echo "Muon audit requires A800" >&2; exit 2; }
        shift
        exec "$python" -m scripts.verify_muon_chunk "$@" ;;
    --benchmark|--autotune|--capacity|--profile|--verify|--stability-test|--check-gpu)
        exec "$python" -m scripts.ampere_bench "$gpu" "$@" ;;
esac
exec "$python" -m scripts.launch_text "$gpu" "$@"
