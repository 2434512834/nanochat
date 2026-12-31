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
tag=${MINIMIND_TAG:-minimind-mini-64m}

case "$phase" in
    base)
        export NANOCHAT_TRAINING_OPS="${NANOCHAT_TRAINING_OPS:-$repo/runs/minimind_64m.json}"
        export NANOCHAT_TRIAL_VOCAB=6400
        horizon=$("$python_cmd" -c '
import sys
import math
import pyarrow.parquet as pq
from nanochat.dataset import get_parquet_paths
from nanochat.tokenizer import RustBPETokenizer

rows = sum(pq.read_metadata(path).num_rows for path in get_parquet_paths("train", sys.argv[1]))
tokenizer = RustBPETokenizer.from_directory(sys.argv[2])
tokens = samples = 0
for path in get_parquet_paths("val", sys.argv[1]):
    with pq.ParquetFile(path) as parquet:
        stride = max(1, parquet.num_row_groups // 8)
        for group in range(0, parquet.num_row_groups, stride):
            texts = parquet.read_row_group(group, columns=["text"]).column("text").to_pylist()
            tokens += sum(len(ids) + 1 for ids in tokenizer.encode(texts))
            samples += len(texts)
positions_per_doc = max(340, math.ceil(tokens * 1.25 / samples))
print(max(1, math.ceil(2 * rows * positions_per_doc / 21760)))
' "$work/base" "$work/tokenizer")
        exec "$python_cmd" -m scripts.base_train \
            --dataset-path="$work/base" --tokenizer-dir="$work/tokenizer" --model-tag="$tag" \
            --depth=8 --aspect-ratio=96 --head-dim=96 --attention=gqa-4 --window-pattern=L \
            --text-profile=plain --ffn-activation=swiglu --ffn-hidden-dim=2432 \
            --tie-word-embeddings --embedding-precision=C \
            --position='{"base":1000000,"max_position_embeddings":768}' --max-seq-len=340 \
            --matrix-optimizer=adamw --embedding-lr=0.00245 --adamw-matrix-lr=0.00245 \
            --adamw-matrix-weight-decay=0.01 --max-grad-norm=1 \
            --device-batch-size=16 --total-batch-size=21760 \
            --num-iterations="$horizon" --finalize-at-epoch-cap --eval-final-only --eval-tokens=43520 \
            --save-every-seconds=3600 --core-metric-every=-1 --sample-every=-1 "$@"
        ;;
    sft|sft-second)
        source=base
        output="$tag-sft"
        parent=$tag
        if [[ $phase == sft-second ]]; then
            source=sft
            parent=$output
            output="$tag-sft-2"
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
