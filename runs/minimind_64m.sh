#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash runs/minimind_64m.sh {base|sft|sft-second} WORK_DIR [training flags]" >&2
    exit 2
fi
phase=$1
work=$(realpath "$2")
shift 2
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$work/checkpoints}"
export NANOCHAT_OFFLINE=1
python_cmd=${MINIMIND_PYTHON:-.venv/bin/python}
profile=${MINIMIND_PROFILE:-zero}
if [[ -z ${MINIMIND_PROFILE:-} && ${MINIMIND_TAG:-} == minimind-full-64m ]]; then
    profile=full
fi
case "$profile" in
    zero|mini)
        profile=zero
        budget="$repo/runs/minimind_zero_64m.json"
        ;;
    full)
        budget="$repo/runs/minimind_64m.json"
        ;;
    *)
        echo "Unknown MiniMind profile: $profile" >&2
        exit 2
        ;;
esac
tag=${MINIMIND_TAG:-minimind-$profile-64m}

resume=0
previous=""
for arg in "$@"; do
    case "$arg" in
        --resume|--resume-step=*|--resume-from-step=[0-9]*) resume=1 ;;
    esac
    if [[ $arg =~ ^[0-9]+$ && ( $previous == --resume-step || $previous == --resume-from-step ) ]]; then
        resume=1
    fi
    previous=$arg
done

case "$phase" in
    base)
        export NANOCHAT_TRAINING_OPS="${NANOCHAT_TRAINING_OPS:-$budget}"
        export NANOCHAT_TRIAL_VOCAB=6400
        if (( resume )); then
            exec "$python_cmd" -m scripts.base_train --dataset-path="$work/base" --model-tag="$tag" "$@"
        fi
        exec "$python_cmd" -m scripts.base_train \
            --dataset-path="$work/base" --tokenizer-dir="$work/tokenizer" --model-tag="$tag" \
            --depth=8 --aspect-ratio=96 --head-dim=96 --attention=gqa-4 --window-pattern=L \
            --text-profile=plain --ffn-activation=swiglu --ffn-hidden-dim=2432 \
            --tie-word-embeddings --embedding-precision=C \
            --position='{"base":1000000,"max_position_embeddings":768}' --max-seq-len=340 \
            --matrix-optimizer=adamw --embedding-lr=0.00245 --adamw-matrix-lr=0.00245 \
            --adamw-matrix-weight-decay=0.01 --max-grad-norm=1 \
            --device-batch-size=16 --total-batch-size=21760 \
            --finalize-at-epoch-cap --eval-final-only --eval-tokens=43520 \
            --save-every-seconds=3600 --core-metric-every=-1 --sample-every=-1 "$@"
        ;;
    sft|sft-second)
        source=base
        output="$tag-sft"
        parent=$tag
        if [[ $phase == sft-second ]]; then
            if [[ $profile != full ]]; then
                echo "The Zero profile has only one SFT pass" >&2
                exit 2
            fi
            source=sft
            parent=$output
            output="$tag-sft-2"
        fi
        if (( resume )); then
            exec "$python_cmd" -m scripts.chat_sft --sft-dataset-path="$work/sft" --model-tag="$output" \
                --save-every-seconds=3600 "$@"
        fi
        exec "$python_cmd" -m scripts.chat_sft \
            --sft-dataset-path="$work/sft" --init-source="$source" --init-model-tag="$parent" \
            --model-tag="$output" --load-optimizer=0 --num-iterations=-1 \
            --embedding-lr=0.00001 --matrix-lr=0.001 --max-grad-norm=1 \
            --max-seq-len=768 --device-batch-size=8 --eval-tokens=1572864 \
            --eval-every=2000 --save-every-seconds=3600 --min-val-task-examples=1 --chatcore-every=-1 "$@"
        ;;
    *)
        echo "Unknown phase: $phase" >&2
        exit 2
        ;;
esac
