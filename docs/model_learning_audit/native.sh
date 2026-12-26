#!/usr/bin/env bash
set -eu
# B is the D4 step 20 directory. O holds the original fixtures. Each run needs a new output directory.
python -m scripts.distill_train --source-dir "$B" --source-step 20 --output-dir "$1" --train "$O/train.jsonl" --validation "$O/validation.jsonl" --cuda-graph off --device cuda --optimizer adamw --compute-dtype float32 --attention-backend sdpa --steps 320 --save-every 160 --lr 0.0004 --accumulation-steps 16 --sampler fair --max-seq-len 64 "${@:2}"
