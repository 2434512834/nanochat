#!/bin/bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/training_helpers.sh"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
nanochat_training_environment existing

LABEL=jan26
FLOPS_BUDGETS=(1e18 2.15e18 4.64e18 1e19)
DEPTHS=(10 12 14 16 18 20)
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
WANDB_RUN="${WANDB_RUN:-scaling_${LABEL}}"
EVAL_TOKENS=$((100 * 524288))
RESULTS_DIR="$NANOCHAT_BASE_DIR/scaling_laws_results_${LABEL}/verified"
"$python" -m scripts.training_result sync "$RESULTS_DIR" scaling

for flops in "${FLOPS_BUDGETS[@]}"; do
    for depth in "${DEPTHS[@]}"; do
        batch=32
        if (( depth >= 20 )); then batch=16; fi
        tag="scaling_${flops}_d${depth}"
        nanochat_sweep_point scaling "$RESULTS_DIR" "$tag" "$depth" "$flops" \
            --attention=mha --target-flops="$flops" --target-param-data-ratio=-1 \
            --run="${WANDB_RUN}_${tag}" --eval-final-only --eval-tokens="$EVAL_TOKENS" \
            --core-metric-every=999999 --core-metric-max-per-task=-1 \
            --sample-every=-1 --save-every=-1 --device-batch-size="$batch"
    done
done

printf 'Verified results: %s/results.csv\n' "$RESULTS_DIR"
