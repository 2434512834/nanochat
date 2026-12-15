#!/usr/bin/env bash
set -euo pipefail

# NANOCHAT_BASE_DIR=/path/to/run bash runs/rl.sh --model-tag=TAG --model-step=STEP
# Use --resume-from-step=STEP instead of --model-step to continue an exact RL checkpoint.
# Set NPROC_PER_NODE for a local multi-GPU launch. An existing Python environment is required.
if [[ -n ${NANOCHAT_TRAIN_PYTHON:-} ]]; then
    python=$(cd -- "$(dirname -- "$NANOCHAT_TRAIN_PYTHON")" && pwd -P)/$(basename -- "$NANOCHAT_TRAIN_PYTHON")
fi
if [[ -d ${NANOCHAT_BASE_DIR:-} ]]; then
    NANOCHAT_BASE_DIR=$(cd -- "$NANOCHAT_BASE_DIR" && pwd -P)
    export NANOCHAT_BASE_DIR
elif [[ $# != 1 || ( $1 != --help && $1 != -h ) ]]; then
    echo 'Set NANOCHAT_BASE_DIR to an existing run containing the selected SFT or RL checkpoint.' >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python=${python:-${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python}
if [[ ! -x $python ]]; then
    printf 'Project Python is not executable: %s\n' "$python" >&2
    exit 2
fi

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
workers=${NPROC_PER_NODE:-1}
if [[ ! $workers =~ ^[1-9][0-9]*$ ]]; then
    echo 'NPROC_PER_NODE must be a positive integer.' >&2
    exit 2
fi
if [[ $workers == 1 || ( $# == 1 && ( $1 == --help || $1 == -h ) ) ]]; then
    exec "$python" -m scripts.chat_rl --require-explicit-source "$@"
fi
exec "$python" -m torch.distributed.run --standalone --nproc_per_node="$workers" \
    -m scripts.chat_rl --require-explicit-source "$@"
