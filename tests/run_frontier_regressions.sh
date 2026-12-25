#!/usr/bin/env bash
# Include the original release gates. A known numerical discrepancy exits nonzero.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled NANOCHAT_DSA_REPRO_DEVICE=cpu
export PYTHONPATH="$PWD:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
exec python -m pytest -p no:cacheprovider --tb=short -q -ra \
    tests/test_frontier_*_regressions.py tests/reproduce_frontier_precision.py \
    tests/reproduce_frontier_dsa.py
