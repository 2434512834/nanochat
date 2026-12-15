#!/bin/bash
set -euo pipefail

# Usage: NANOCHAT_DATASET_DIR=/path/to/data bash runs/miniseries.sh [series_name]
source "$(dirname -- "${BASH_SOURCE[0]}")/training_helpers.sh"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ -n ${SKIP_SETUP:-} ]]; then
    nanochat_training_environment existing
else
    nanochat_training_environment gpu
    "$python" -m scripts.tok_train --max-chars=2000000000
fi

SERIES_NAME="${1:-${SERIES_NAME:-$(date +%b%d | tr '[:upper:]' '[:lower:]')}}"
[[ $SERIES_NAME =~ ^[A-Za-z0-9_-][A-Za-z0-9_.-]*$ ]] || { echo "Invalid series name" >&2; exit 2; }
DEPTHS=(12 14 16 18 20 22 24 26)
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
WANDB_RUN="${WANDB_RUN:-${SERIES_NAME}_miniseries}"
RESULTS_DIR="$NANOCHAT_BASE_DIR/${SERIES_NAME}_miniseries_results/verified"
"$python" -m scripts.training_result sync "$RESULTS_DIR" series

for depth in "${DEPTHS[@]}"; do
    batch=32
    if (( depth >= 20 )); then batch=16; fi
    tag="${SERIES_NAME}_miniseries_d${depth}"
    nanochat_sweep_point series "$RESULTS_DIR" "$tag" "$depth" "" \
        --attention=mha --run="${WANDB_RUN}_d${depth}" --eval-final-only --eval-tokens=$((80 * 524288)) \
        --core-metric-every=999999 --core-metric-max-per-task=-1 \
        --sample-every=-1 --save-every=-1 --device-batch-size="$batch"
done

printf 'Verified results: %s/results.csv\n' "$RESULTS_DIR"
