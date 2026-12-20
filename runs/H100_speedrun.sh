#!/bin/bash
set -euo pipefail

# This script is configured to train your own GPT-2 grade LLM (pretraining + finetuning)
# It is designed to run on a blank 8XH100 GPU node and takes approximately 1.5 hours to complete.
# Set NANOCHAT_DATASET_DIR to your local pretraining Parquet directory before running.

# 1) Example launch (simplest):
# bash runs/H100_speedrun.sh
# 2) Example launch in a screen session (because the run takes ~1.5 hours):
# screen -L -Logfile runs/speedrun.log -S speedrun bash runs/H100_speedrun.sh
# 3) Example launch with wandb logging, but see below for setting up wandb first:
# WANDB_RUN=speedrun screen -L -Logfile runs/speedrun.log -S speedrun bash runs/H100_speedrun.sh

source "$(dirname -- "${BASH_SOURCE[0]}")/training_helpers.sh"
export OMP_NUM_THREADS=1
nanochat_training_environment gpu
nanochat_new_training_run speedrun
model_tag=d24
torchrun=("$python" -m torch.distributed.run --standalone --nproc_per_node=8)

# -----------------------------------------------------------------------------
# wandb setup
# If you wish to use wandb for logging (it's nice!, recommended).
# 1) Make sure to first log in to wandb, e.g. run:
#    `wandb login`
# 2) Set the WANDB_RUN environment variable when running this script, e.g.:
#    `WANDB_RUN=d26 bash H100_speedrun.sh`
WANDB_RUN=${WANDB_RUN:-dummy}

# -----------------------------------------------------------------------------
# Tokenizer

# train the default 32,768-token vocabulary on ~2B characters of data
if [[ -n ${NANOCHAT_TOKENIZER_DIR:-} || -n ${NANOCHAT_TOKENIZER_SHA256:-} ]]; then
    : "${NANOCHAT_TOKENIZER_DIR:?provide the original tokenizer directory}"
    : "${NANOCHAT_TOKENIZER_SHA256:?provide the confirmed tokenizer snapshot hash}"
    ln -s -- "$(realpath -e -- "$NANOCHAT_TOKENIZER_DIR")" "$NANOCHAT_BASE_DIR/tokenizer"
    "$python" -c 'from nanochat.tokenizer import get_tokenizer; print("Verified vocabulary:", get_tokenizer().get_vocab_size())'
else
    "$python" -m scripts.tok_train
fi
base_args=(--depth=24 --target-param-data-ratio=8 --device-batch-size=16 --fp8)
echo "Checking FP8 forward, dInput and dWeight on all eight H100s"
"${torchrun[@]}" -m scripts.fp8_preflight "${base_args[@]}" \
    --require-h100 --report-dir="$NANOCHAT_BASE_DIR/fp8_preflight"

# evaluate the tokenizer (report compression ratio etc.)
"$python" -m scripts.tok_eval

# -----------------------------------------------------------------------------
# Base model (pretraining)

# d24 model (slightly undertrained to beat GPT-2 => decrease data:params ratio from compute optimal 10.5 (default) to 8)
"${torchrun[@]}" -m scripts.base_train "${base_args[@]}" --run="$WANDB_RUN" --model-tag="$model_tag" \
    --eval-final-only --eval-tokens=$((80 * 524288))
base_step=$("$python" -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" "$model_tag" base)
# evaluate the model: CORE metric, BPB on train/val, and draw samples
"${torchrun[@]}" -m scripts.base_eval --device-batch-size=16 --model-tag="$model_tag" --step="$base_step"

# -----------------------------------------------------------------------------
# SFT (teach the model conversation special tokens, tool use, multiple choice)

# run SFT and eval the model
"${torchrun[@]}" -m scripts.chat_sft --run="$WANDB_RUN" --model-tag="$model_tag" --model-step="$base_step"
sft_step=$("$python" -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" "$model_tag" sft)
"${torchrun[@]}" -m scripts.chat_eval -i sft --model-tag="$model_tag" --step="$sft_step"

# chat with the model over CLI! Leave out the -p to chat interactively
# python -m scripts.chat_cli -p "Why is the sky blue?"
