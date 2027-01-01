# Shared single-node BASE launcher for A100 and A800.
source "$(dirname -- "${BASH_SOURCE[0]}")/training_helpers.sh"

nanochat_ampere_base() {
    local gpu=$1
    shift
    if (( $# != 0 )); then
        echo "Set the launcher variables in runs/FORMAL_TRAINING.md. Positional arguments are unsupported." >&2
        return 2
    fi

    : "${NPROC_PER_NODE:?set the number of local GPUs}"
    : "${DEPTH:?set the model depth}"
    : "${MAX_SEQ_LEN:?set the training context length}"
    : "${DEVICE_BATCH_SIZE:?set the microbatch size per GPU}"
    : "${TOTAL_BATCH_SIZE:?set the global batch size in tokens}"
    : "${NUM_ITERATIONS:?set the number of optimizer steps}"
    : "${CUDA_GRAPH:?set CUDA_GRAPH to on or off}"
    : "${MAX_GRAD_NORM:?set a clipping threshold or off}"
    : "${NANOCHAT_TOKENIZER_DIR:?set the pinned tokenizer directory}"
    : "${NANOCHAT_TOKENIZER_SHA256:?set the pinned tokenizer snapshot hash}"
    : "${NANOCHAT_DATASET_DIR:?set the audited Parquet dataset directory}"
    export NANOCHAT_TOKENIZER_SHA256
    export OMP_NUM_THREADS=1
    if [[ ${OPTIMIZER_AUDIT_EVERY:-0} != 0 ]]; then
        echo "OPTIMIZER_AUDIT_EVERY is unsupported by scripts.base_train." >&2
        return 2
    fi

    local name
    for name in NPROC_PER_NODE DEPTH MAX_SEQ_LEN DEVICE_BATCH_SIZE TOTAL_BATCH_SIZE NUM_ITERATIONS; do
        if [[ ! ${!name} =~ ^[1-9][0-9]*$ ]]; then
            printf '%s must be a positive integer\n' "$name" >&2
            return 2
        fi
    done
    case $CUDA_GRAPH in
        off) ;;
        on)
            if (( NPROC_PER_NODE != 1 )); then
                echo "CUDA_GRAPH=on requires NPROC_PER_NODE=1." >&2
                return 2
            fi
            ;;
        *) echo "CUDA_GRAPH must be on or off." >&2; return 2 ;;
    esac
    local update_tokens=$(( NPROC_PER_NODE * DEVICE_BATCH_SIZE * MAX_SEQ_LEN ))
    if (( update_tokens <= 0 || TOTAL_BATCH_SIZE % update_tokens != 0 )); then
        echo "TOTAL_BATCH_SIZE must be divisible by NPROC_PER_NODE * DEVICE_BATCH_SIZE * MAX_SEQ_LEN." >&2
        return 2
    fi
    if [[ $CUDA_GRAPH == on ]] && (( NUM_ITERATIONS * (TOTAL_BATCH_SIZE / update_tokens) < 4 )); then
        echo "CUDA_GRAPH=on requires at least four microsteps." >&2
        return 2
    fi

    local tokenizer_dir
    local attention_backend=${NANOCHAT_TRAIN_ATTENTION_BACKEND:-auto}
    local deterministic_args=()
    local fa2_deterministic_default=off
    if [[ $attention_backend == fa2 ]]; then fa2_deterministic_default=on; fi
    case ${FA2_DETERMINISTIC:-$fa2_deterministic_default} in
        on)
            if [[ $attention_backend != fa2 ]]; then
                echo "FA2_DETERMINISTIC=on requires NANOCHAT_TRAIN_ATTENTION_BACKEND=fa2." >&2
                return 2
            fi
            deterministic_args+=(--fa2-deterministic)
            ;;
        off) ;;
        *) echo "FA2_DETERMINISTIC must be on or off." >&2; return 2 ;;
    esac
    tokenizer_dir=$(realpath -e -- "$NANOCHAT_TOKENIZER_DIR")
    nanochat_training_environment existing
    "$python" - "$gpu" "$NPROC_PER_NODE" "$tokenizer_dir" <<'PY'
import os
import sys

import torch
import torch.distributed as dist

from nanochat.gpu_profiles.detect import resolve
from nanochat.tokenizer import RustBPETokenizer

gpu, processes, tokenizer_dir = sys.argv[1:]
processes = int(processes)
if not torch.cuda.is_available() or torch.cuda.device_count() < processes:
    raise SystemExit(f"{processes} visible CUDA GPUs are required")
if processes > 1 and not dist.is_nccl_available():
    raise SystemExit("Multi-GPU training requires NCCL")
for index in range(processes):
    resolve(gpu, torch.cuda.get_device_name(index), torch.cuda.get_device_capability(index))
RustBPETokenizer.from_directory(tokenizer_dir, expected_sha256=os.environ["NANOCHAT_TOKENIZER_SHA256"])
PY

    "$python" - "$NANOCHAT_DATASET_DIR" "${NANOCHAT_DATA_REVIEW_FILE:-}" <<'PY'
import sys
from pathlib import Path
from scripts.base_preflight_launch import audit_base_datasets

dataset, review = sys.argv[1:]
audit_base_datasets(["--dataset-path", dataset], [Path(review)] if review else [])
PY

    nanochat_new_training_run "$gpu-base"
    ln -s -- "$tokenizer_dir" "$NANOCHAT_BASE_DIR/tokenizer"

    local launch=("$python")
    if (( NPROC_PER_NODE > 1 )); then
        launch+=(-m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE")
    fi
    local clip_args=()
    if [[ $MAX_GRAD_NORM != off ]]; then
        clip_args+=(--max-grad-norm="$MAX_GRAD_NORM")
    fi
    local profile_args=()
    if [[ -n ${TRAIN_PROFILE_DIR:-} ]]; then
        profile_args+=(--train-profile-dir="$TRAIN_PROFILE_DIR" --train-profile-steps="${TRAIN_PROFILE_STEPS:-3}")
    fi
    local rope_args=()
    if [[ ${ROPE_MODE:-native} != native ]]; then
        echo 'Only native RoPE is supported' >&2
        return 1
    fi
    if [[ -n ${ROPE_BASE:-} ]]; then rope_args+=(--rope-base="$ROPE_BASE"); fi
    if [[ -n ${ROPE_PARTIAL_ROTARY_FACTOR:-} ]]; then
        rope_args+=(--rope-partial-rotary-factor="$ROPE_PARTIAL_ROTARY_FACTOR")
    fi
    if [[ -n ${ROPE_INITIAL_MAX_POSITION:-} ]]; then
        rope_args+=(--rope-initial-max-position="$ROPE_INITIAL_MAX_POSITION")
    fi
    if [[ -n ${ROPE_MAX_POSITION_EMBEDDINGS:-} ]]; then
        rope_args+=(--rope-max-position-embeddings="$ROPE_MAX_POSITION_EMBEDDINGS")
    fi
    case ${ROPE_DYNAMIC_CACHE:-on} in
        on) ;;
        off) rope_args+=(--no-rope-dynamic-cache) ;;
        *) echo "ROPE_DYNAMIC_CACHE must be on or off." >&2; return 2 ;;
    esac
    local model_tag="d$DEPTH"
    local -a ffn_args=()
    if [[ -n ${FFN_ACTIVATION:-} ]]; then ffn_args+=("--ffn-activation=$FFN_ACTIVATION"); fi
    if [[ -n ${FFN_EXPANSION:-} ]]; then ffn_args+=("--ffn-expansion=$FFN_EXPANSION"); fi
    if [[ -n ${FFN_HIDDEN_DIM:-} ]]; then ffn_args+=("--ffn-hidden-dim=$FFN_HIDDEN_DIM"); fi
    if [[ -n ${FFN_ALIGN:-} ]]; then ffn_args+=("--ffn-align=$FFN_ALIGN"); fi
    "${launch[@]}" -m scripts.base_train \
        "${ffn_args[@]}" \
        --device-type=cuda --gpu-model="$gpu" --compute-dtype=bfloat16 \
        --attention=mha --attention-backend="$attention_backend" \
        "${deterministic_args[@]}" --embedding-precision="${EMBEDDING_PRECISION:-A}" \
        "${rope_args[@]}" \
        --full-sequence-backend=standard --window-pattern=L \
        --ngram-buckets=0 --mtp-depth=0 \
        --fused-ce="${FUSED_CE:-off}" \
        --cuda-graph="$CUDA_GRAPH" --compile-projection=off --compile-rmsnorm=off \
        --grouped-gemm=off --moe-fusion=off --tune-gemm=off \
        --depth="$DEPTH" --max-seq-len="$MAX_SEQ_LEN" \
        --device-batch-size="$DEVICE_BATCH_SIZE" --total-batch-size="$TOTAL_BATCH_SIZE" \
        --num-iterations="$NUM_ITERATIONS" --muon-ns-steps="${MUON_NS_STEPS:-5}" \
        --matrix-lr="${MATRIX_LR:-0.02}" --embedding-lr="${EMBEDDING_LR:-0.3}" \
        --unembedding-lr="${UNEMBEDDING_LR:-0.008}" --scalar-lr="${SCALAR_LR:-0.5}" \
        --weight-decay="${WEIGHT_DECAY:-0.28}" "${clip_args[@]}" "${profile_args[@]}" \
        --dataset-path="$NANOCHAT_DATASET_DIR" --model-tag="$model_tag" \
        --run="${WANDB_RUN:-dummy}" --eval-every="${EVAL_EVERY:-250}" \
        --eval-tokens="${EVAL_TOKENS:-41943040}" --save-every="${SAVE_EVERY:-250}" \
        --core-metric-every=-1 --sample-every=-1
    local final_step
    final_step=$(nanochat_final_step "$model_tag" base)
    if [[ $final_step != "$NUM_ITERATIONS" ]]; then
        printf 'BASE checkpoint step %s does not match requested step %s\n' "$final_step" "$NUM_ITERATIONS" >&2
        return 1
    fi
    printf 'Verified BASE checkpoint at step %s\n' "$final_step"
}
