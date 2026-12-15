#!/bin/bash
set -euo pipefail

# Showing an example run for exercising some of the code paths on the CPU (or MPS on Macbooks)
# This script was last updated/tuned on Jan 17, 2026.

# Run as:
# NANOCHAT_DATASET_DIR=/path/to/pretraining-data bash runs/runcpu.sh

# NOTE: Training LLMs requires GPU compute and $$$. You will not get far on your Macbook.
# Think of this run as educational/fun demo, not something you should expect to work well.
# You may also want to run this script manually and one by one, copy pasting commands into your terminal.

source "$(dirname -- "${BASH_SOURCE[0]}")/training_helpers.sh"
nanochat_training_environment cpu
nanochat_new_training_run runcpu
WANDB_RUN=${WANDB_RUN:-dummy}
model_tag=d6

# train tokenizer on ~2B characters (~34 seconds on my MacBook Pro M3 Max)
"$python" -m scripts.tok_train --max-chars=2000000000
"$python" -m scripts.tok_eval

# train a small 6 layer model
# I tuned this run to complete in about 30 minutes on my MacBook Pro M3 Max.
# To get better results, try increasing num_iterations, or get other ideas from your favorite LLM.
"$python" -m scripts.base_train \
    --model-tag="$model_tag" \
    --depth=6 \
    --head-dim=64 \
    --window-pattern=L \
    --max-seq-len=512 \
    --device-batch-size=32 \
    --total-batch-size=16384 \
    --eval-every=100 \
    --eval-tokens=524288 \
    --core-metric-every=-1 \
    --sample-every=100 \
    --num-iterations=5000 \
    --run="$WANDB_RUN"
base_step=$("$python" -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" "$model_tag" base)
"$python" -m scripts.base_eval --model-tag="$model_tag" --step="$base_step" \
    --device-batch-size=1 --split-tokens=16384 --max-per-task=16

# SFT (~10 minutes on my MacBook Pro M3 Max)
"$python" -m scripts.chat_sft \
    --model-tag="$model_tag" --model-step="$base_step" \
    --eval-every=200 \
    --eval-tokens=524288 \
    --num-iterations=1500 \
    --run="$WANDB_RUN"
sft_step=$("$python" -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" "$model_tag" sft)
printf 'Completed Base step %s and SFT step %s in %s\n' "$base_step" "$sft_step" "$NANOCHAT_BASE_DIR"

# Chat with the model over CLI
# The model should be able to say that it is Paris.
# It might even know that the color of the sky is blue.
# Sometimes the model likes it if you first say Hi before you ask it questions.
# NANOCHAT_BASE_DIR=/path/to/the/run python -m scripts.chat_cli --model-tag=d6 --step=1500 -p "What is the capital of France?"
