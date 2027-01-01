#!/usr/bin/env bash
set -euo pipefail
work=$(realpath "$1")
raw=$(realpath "$2")
official=$(realpath "$3")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$work/source"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 NANOCHAT_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=12
export CUDA_VISIBLE_DEVICES=""
py=${MINIMIND_PYTHON:?Set MINIMIND_PYTHON to the existing Linux training environment}

exec 9>"$work/.prepare.lock"
flock -n 9
printf '%s %s\n' "$(date -Is)" prepare-start
"$py" -m scripts.minimind_workflow sources "$raw" zero > "$work/source-data.txt"
if [[ ! -d "$work/base" ]]; then
    "$py" -m scripts.prepare_minimind "$raw/pretrain_t2t_mini.jsonl" --output "$work/base" > "$work/base-data.log"
fi
"$py" -m scripts.minimind_workflow verify-prepared "$work/base" pretrain_t2t_mini.jsonl --binding "$work/base-data.sha256"
if [[ ! -d "$work/tokenizer" ]]; then
    "$py" -m scripts.tok_train --dataset-path "$work/base" --vocab-size 6400 --max-chars 64000000 \
        --output-dir "$work/tokenizer" > "$work/tokenizer.log" 2>&1
fi
if [[ ! -f "$work/tokenizer-comparison.json" ]]; then
    "$py" -m scripts.minimind_tokenizer_audit --tokenizer-dir "$work/tokenizer" --validation-data "$work/base" \
        --official-tokenizer "$official/tokenizer.json" --validation-rows 10000 \
        --output "$work/tokenizer-comparison.json" > "$work/tokenizer-comparison.log"
fi
if [[ ! -d "$work/sft" ]]; then
    "$py" -m scripts.prepare_minimind "$raw/sft_t2t_mini.jsonl" --output "$work/sft" \
        --tokenizer-dir "$work/tokenizer" --context 768 > "$work/sft-data.log"
fi
"$py" -m scripts.minimind_workflow verify-prepared "$work/sft" sft_t2t_mini.jsonl \
    --tokenizer-dir "$work/tokenizer" --binding "$work/sft-data.sha256"
printf '%s %s\n' "$(date -Is)" prepare-done
