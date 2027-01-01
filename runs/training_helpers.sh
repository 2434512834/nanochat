# Shared setup and completion checks for training launchers.

nanochat_training_environment() {
    local extra=$1
    if [[ ! -d "${NANOCHAT_DATASET_DIR:-}" ]]; then
        echo "Set NANOCHAT_DATASET_DIR to an existing local Parquet dataset directory." >&2
        return 1
    fi
    NANOCHAT_DATASET_DIR=$(cd -- "$NANOCHAT_DATASET_DIR" && pwd -P)
    local storage_root=${NANOCHAT_BASE_DIR:-"$HOME/.cache/nanochat"}
    mkdir -p -- "$storage_root"
    NANOCHAT_BASE_DIR=$(cd -- "$storage_root" && pwd -P)
    export NANOCHAT_DATASET_DIR NANOCHAT_BASE_DIR
    if [[ -n ${NANOCHAT_TRAIN_PYTHON:-} ]]; then
        python=$(cd -- "$(dirname -- "$NANOCHAT_TRAIN_PYTHON")" && pwd -P)/$(basename -- "$NANOCHAT_TRAIN_PYTHON")
    fi
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    if [[ -z ${NANOCHAT_TRAIN_PYTHON:-} ]]; then
        if [[ $extra != existing ]]; then
            command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
            if ! command -v uv >/dev/null; then
                export PATH="$HOME/.local/bin:$PATH"
            fi
            # Preserve optional data, development, and backend packages already installed.
            uv sync --locked --inexact --extra "$extra" || return
        fi
        python="$PWD/${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
        if [[ ${UV_PROJECT_ENVIRONMENT:-} = /* ]]; then
            python="$UV_PROJECT_ENVIRONMENT/bin/python"
        fi
    fi
    if [[ ! -x $python ]]; then
        echo "Project Python is not executable: $python" >&2
        return 2
    fi
    "$python" -c 'from nanochat.dataset import list_parquet_files; list_parquet_files()'
}

nanochat_new_training_run() {
    local prefix=$1
    mkdir -p -- "$NANOCHAT_BASE_DIR/runs"
    NANOCHAT_BASE_DIR=$(mktemp -d -- "$NANOCHAT_BASE_DIR/runs/$prefix-XXXXXXXX")
    printf 'nanochat run directory: %s\n' "$NANOCHAT_BASE_DIR"
}

nanochat_final_step() {
    local tag=$1 stage=$2 step
    step=$("$python" -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" "$tag" "$stage") || return "$?"
    if [[ ! $step =~ ^[1-9][0-9]*$ ]]; then
        printf 'Invalid %s final checkpoint step: %q\n' "$stage" "$step" >&2
        return 2
    fi
    printf '%s\n' "$step"
}

nanochat_sweep_workers() {
    if [[ -z ${NPROC_PER_NODE:-} ]]; then
        # Ask the training runtime to resolve CUDA masks, including UUIDs and disabled devices.
        NPROC_PER_NODE=$("$python" -c 'import torch; print(max(1, torch.cuda.device_count()))')
    fi
    if [[ ! $NPROC_PER_NODE =~ ^[1-9][0-9]*$ ]]; then
        echo 'NPROC_PER_NODE must be a positive integer.' >&2
        return 2
    fi
}

nanochat_sweep_point() {
    local kind=$1 results=$2 tag=$3 depth=$4 budget=$5
    shift 5
    local attempt status
    local result_args=()
    if [[ -n $budget ]]; then
        result_args+=(--budget "$budget")
    fi
    if [[ -f $results/completed/$tag.json ]]; then
        "$python" -m scripts.training_result verify "$results" "$kind" \
            "$tag" "$depth" "${result_args[@]}" || return "$?"
        printf 'Skipping %s (verified completion)\n' "$tag"
        return 0
    fi
    attempt=$(mktemp -d -- "$results/$tag-XXXXXXXX")
    ln -s -- "$NANOCHAT_BASE_DIR/tokenizer" "$attempt/tokenizer"
    printf 'Training %s in %s\n' "$tag" "$attempt"
    if NANOCHAT_BASE_DIR="$attempt" "$python" -m torch.distributed.run \
        --standalone --nproc_per_node="$NPROC_PER_NODE" -m scripts.base_train \
        --depth="$depth" --model-tag="$tag" "$@" 2>&1 | tee "$attempt/train.log"; then
        if "$python" -m scripts.training_result record "$results" "$kind" \
            "$attempt" "$tag" "$depth" "${result_args[@]}"; then
            return 0
        else
            status=$?
        fi
    else
        status=$?
    fi
    printf '%s\n' "$status" >"$attempt/failed.exit"
    return "$status"
}
