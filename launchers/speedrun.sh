#!/usr/bin/env bash
set -Eeuo pipefail

# Shared pipeline for the launcher profiles. Run with an installed project runtime.
if [[ "${1:-}" == --help ]]; then
    cat <<'HELP'
Usage: bash launchers/speedrun.sh [--dry-run]

Required for all profiles:
  NANOCHAT_BASE_DIR           Absolute directory for run artifacts
  NANOCHAT_DATA_DIR           Prepared BASE Parquet directory
  NANOCHAT_CORPUS_MANIFEST    Tokenizer training corpus manifest
  NANOCHAT_TOKENIZER_AUDIT    Full pretraining corpus audit for tokenizer training
  NANOCHAT_CONTAMINATION_REFERENCE  Benchmark JSONL unless a BASE audit is supplied

Required for chat profiles: set NANOCHAT_DIALOGUE_INPUT and NANOCHAT_DIALOGUE_VAL_INPUT, or NANOCHAT_SFT_MIXTURE.
Required for A800/4090: set NANOCHAT_TRAIN_ATTENTION_BACKEND to fa2 or sdpa for BASE and SFT.

Optional:
  NANOCHAT_TOKENIZER_TYPE     bpe (default) or word (local experiment)
  NANOCHAT_TOKENIZER_DIR      Copy an existing tokenizer bundle (manifest and tokenizer audit then optional)
  NANOCHAT_EXPECTED_VOCAB_SIZE  BPE vocabulary size (CUDA profiles require 13000; CPU smoke may override)
  NANOCHAT_TOKENIZER_EVAL_MANIFEST  Independent quality-gate evaluation manifest (required for BPE)
  NANOCHAT_REQUIRE_MATH_CONTEXT    Require math atomic/context checks (default: 0)
  NANOCHAT_BASE_AUDIT         Reuse a P0 audit bound to the selected tokenizer and BASE data
  NANOCHAT_SFT_MIXTURE        SFT mixture JSON
  NANOCHAT_CHAT_EVAL_TASKS    SFT benchmark tasks (use | to separate names, or all)
  NANOCHAT_SFT_AUDIT          SFT audit for local mixture inputs
  NANOCHAT_DIALOGUE_INPUT    Raw multi-turn JSON/JSONL/JSONL.GZ/Parquet for local SFT
  NANOCHAT_DIALOGUE_VAL_INPUT  Raw validation file for local SFT
  NANOCHAT_DIALOGUE_FORMAT   auto (default), lccc, or belle-multiturn
  NANOCHAT_PYTHON             Python executable (default: python from your active environment)
  NANOCHAT_NPROC_PER_NODE     GPU count (A800/4090/scaling_laws default to 1; speedrun/miniseries to 8)
  NANOCHAT_HARDWARE_PRESET    A800/4090 profile override (use off for an eager baseline)
  NANOCHAT_DEVICE_BATCH_SIZE A800/4090 microbatch override, with fixed tokens per update
  NANOCHAT_GQA_GROUP_SIZE    A800/4090 fresh BASE model GQA group size (default: 0)
  NANOCHAT_BASE_COMPILE_MODE  A800/4090 BASE-only override (eager, default, reduce-overhead, max-autotune, max-autotune-no-cudagraphs)
  NANOCHAT_BASE_COMPILE_OPTIMIZER A800/4090 BASE-only Muon compilation override (0 or 1)
  NANOCHAT_TRAIN_ATTENTION_BACKEND  BASE and SFT attention (sdpa for other profiles unless set)
  NANOCHAT_BASE_ATTENTION_BACKEND   Legacy alias for NANOCHAT_TRAIN_ATTENTION_BACKEND
  NANOCHAT_BASE_LOSS_IMPL     A800/4090 BASE-only loss override (full, chunked, liger_fused)
  NANOCHAT_BASE_DATALOADER_CUDA_STREAM  A800/4090 single-GPU BASE copy-stream experiment (0 or 1)
  NANOCHAT_BASE_TRAINING_TIMING_SYNC    A800/4090 BASE-only timing fence (device or consumer)

--dry-run prints commands without requiring data files or starting training.
Use a fresh artifact directory for each run.
HELP
    exit 0
fi

if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != --dry-run ]]; then
    echo "Usage: $0 [--dry-run|--help]" >&2
    exit 2
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

profile="${NANOCHAT_LAUNCH_PROFILE:-speedrun}"
device=cuda
workers=1
mode=chat
case "$profile" in
    speedrun) workers=8; depth=24; seq=2048; batch=4; accumulation=4; steps=3000; sft_steps=300; vocab=13000; chars=2000000000 ;;
    4060) depth=6; seq=512; batch=1; accumulation=8; steps=500; sft_steps=50; vocab=13000; chars=100000000 ;;
    3090|4090) depth=12; seq=1024; batch=2; accumulation=8; steps=1000; sft_steps=100; vocab=13000; chars=500000000 ;;
    a800) depth=18; seq=2048; batch=4; accumulation=8; steps=1600; sft_steps=160; vocab=13000; chars=1000000000 ;;
    runcpu) device=cpu; depth=4; seq=256; batch=1; accumulation=4; steps=100; sft_steps=20; vocab=4096; chars=20000000 ;;
    miniseries|scaling_laws)
        mode="$profile"; workers=8; seq=2048; batch=2; accumulation=4; vocab=13000; chars=2000000000 ;;
    *) echo "Unknown launcher profile: $profile" >&2; exit 2 ;;
esac
attention_backend="${NANOCHAT_TRAIN_ATTENTION_BACKEND:-${NANOCHAT_BASE_ATTENTION_BACKEND:-}}"
if [[ -n "${NANOCHAT_TRAIN_ATTENTION_BACKEND:-}" && -n "${NANOCHAT_BASE_ATTENTION_BACKEND:-}" &&
      "$NANOCHAT_TRAIN_ATTENTION_BACKEND" != "$NANOCHAT_BASE_ATTENTION_BACKEND" ]]; then
    echo 'NANOCHAT_TRAIN_ATTENTION_BACKEND conflicts with NANOCHAT_BASE_ATTENTION_BACKEND' >&2
    exit 2
fi
case "$profile" in
    a800|4090)
        case "$attention_backend" in
            fa2|sdpa) ;;
            *) echo 'A800/4090 require NANOCHAT_TRAIN_ATTENTION_BACKEND=fa2 or sdpa' >&2; exit 2 ;;
        esac
        ;;
    *) attention_backend="${attention_backend:-sdpa}" ;;
esac
case "$attention_backend" in
    sdpa|fa2|fa3) ;;
    *) echo 'NANOCHAT_TRAIN_ATTENTION_BACKEND must be sdpa, fa2, or fa3' >&2; exit 2 ;;
esac
case "$profile" in
    a800|4090|scaling_laws) workers="${NANOCHAT_NPROC_PER_NODE:-1}" ;;
    speedrun|miniseries) workers="${NANOCHAT_NPROC_PER_NODE:-8}" ;;
esac
if [[ ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "NANOCHAT_NPROC_PER_NODE must be a positive integer" >&2
    exit 2
fi

tokens_per_rank=$((seq * batch * accumulation))
head_dim=64
runtime_args=(--hardware-preset off --no-compile)
base_model_args=()
case "$profile" in
    a800|4090)
        hardware_preset="${NANOCHAT_HARDWARE_PRESET:-$profile}"
        runtime_args=(--hardware-preset "$hardware_preset" --profile-jsonl auto)
        batch="${NANOCHAT_DEVICE_BATCH_SIZE:-$batch}"
        if [[ ! "$batch" =~ ^[1-9][0-9]?$ ]] || (( tokens_per_rank % (seq * batch) != 0 )); then
            echo 'NANOCHAT_DEVICE_BATCH_SIZE must be positive and divide the original per-rank sequences per update' >&2
            exit 2
        fi
        if [[ -n "${NANOCHAT_GQA_GROUP_SIZE:-}" ]]; then
            base_model_args+=(--gqa-group-size "$NANOCHAT_GQA_GROUP_SIZE")
        fi
        case "${NANOCHAT_BASE_COMPILE_MODE:-}" in
            '') ;;
            eager) base_model_args+=(--no-compile) ;;
            default|reduce-overhead|max-autotune|max-autotune-no-cudagraphs)
                base_model_args+=(--compile --compile-mode "$NANOCHAT_BASE_COMPILE_MODE") ;;
            *) echo 'Invalid NANOCHAT_BASE_COMPILE_MODE' >&2; exit 2 ;;
        esac
        case "${NANOCHAT_BASE_COMPILE_OPTIMIZER:-}" in
            '') ;;
            0) base_model_args+=(--no-compile-optimizer) ;;
            1) base_model_args+=(--compile-optimizer) ;;
            *) echo 'NANOCHAT_BASE_COMPILE_OPTIMIZER must be 0 or 1' >&2; exit 2 ;;
        esac
        case "${NANOCHAT_BASE_LOSS_IMPL:-}" in
            '') ;;
            full|chunked|liger_fused) base_model_args+=(--loss-impl "$NANOCHAT_BASE_LOSS_IMPL") ;;
            *) echo 'Invalid NANOCHAT_BASE_LOSS_IMPL' >&2; exit 2 ;;
        esac
        case "${NANOCHAT_BASE_DATALOADER_CUDA_STREAM:-0}" in
            0) ;;
            1)
                if (( workers != 1 )); then
                    echo 'NANOCHAT_BASE_DATALOADER_CUDA_STREAM requires one GPU' >&2
                    exit 2
                fi
                base_model_args+=(--async-dataloader --dataloader-cuda-stream)
                ;;
            *) echo 'NANOCHAT_BASE_DATALOADER_CUDA_STREAM must be 0 or 1' >&2; exit 2 ;;
        esac
        case "${NANOCHAT_BASE_TRAINING_TIMING_SYNC:-device}" in
            device) ;;
            consumer)
                if [[ "${NANOCHAT_BASE_DATALOADER_CUDA_STREAM:-0}" != 1 ]]; then
                    echo 'Consumer timing synchronization requires NANOCHAT_BASE_DATALOADER_CUDA_STREAM=1' >&2
                    exit 2
                fi
                base_model_args+=(--training-timing-sync consumer)
                ;;
            *) echo 'NANOCHAT_BASE_TRAINING_TIMING_SYNC must be device or consumer' >&2; exit 2 ;;
        esac
        ;;
esac

dry_run=0
if [[ "${1:-}" == --dry-run ]]; then dry_run=1; fi
python_bin="${NANOCHAT_PYTHON:-python}"
export NANOCHAT_TOKENIZER_TYPE="${NANOCHAT_TOKENIZER_TYPE:-bpe}"
case "$NANOCHAT_TOKENIZER_TYPE" in
    bpe) tokenizer_slot=tokenizer ;;
    word) tokenizer_slot=tokenizer_word ;;
    *) echo 'NANOCHAT_TOKENIZER_TYPE must be bpe or word' >&2; exit 2 ;;
esac
reuse_vocab_args=()
if [[ -n "${NANOCHAT_EXPECTED_VOCAB_SIZE:-}" ]]; then
    if [[ ! "$NANOCHAT_EXPECTED_VOCAB_SIZE" =~ ^[1-9][0-9]*$ ]]; then
        echo 'NANOCHAT_EXPECTED_VOCAB_SIZE must be a positive integer' >&2
        exit 2
    fi
    if [[ "$NANOCHAT_TOKENIZER_TYPE" != bpe ]]; then
        echo 'NANOCHAT_EXPECTED_VOCAB_SIZE requires the BPE tokenizer' >&2
        exit 2
    fi
    if [[ "$device" == cuda && "$NANOCHAT_EXPECTED_VOCAB_SIZE" != 13000 ]]; then
        echo 'CUDA BPE profiles require a vocabulary of 13000' >&2
        exit 2
    fi
    vocab="$NANOCHAT_EXPECTED_VOCAB_SIZE"
fi
if [[ "$NANOCHAT_TOKENIZER_TYPE" == bpe ]]; then
    reuse_vocab_args+=(--expected-vocab-size "$vocab")
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

if (( ! dry_run )) && [[ "$attention_backend" == fa2 ]]; then
    "$python_bin" - "$workers" "$head_dim" <<'PY'
import sys

import torch

from nanochat.common import COMPUTE_DTYPE
from nanochat.model.flash_attention import attention_backend, explain_attention_backend

workers, head_dim = map(int, sys.argv[1:])
devices = torch.cuda.device_count()
if devices < workers:
    raise SystemExit(f"FA2 is unavailable: requested {workers} CUDA device(s), found {devices}")
try:
    with attention_backend("fa2"):
        for rank in range(workers):
            device = f"cuda:{rank}"
            backend, reason = explain_attention_backend(device=device, dtype=COMPUTE_DTYPE, head_dim=head_dim)
            if backend != "flash_attention_2":
                raise RuntimeError(f"{device}: {reason}")
except RuntimeError as exc:
    raise SystemExit(f"FA2 is unavailable: {exc}") from exc
PY
fi

require_input() {
    local name="$1" type="$2"
    if (( dry_run )); then
        printf -v "$name" '%s' "${!name:-/example/$name}"
    elif [[ -z "${!name:-}" || "${!name}" != /* ]]; then
        echo "$name must be an absolute path" >&2
        exit 2
    elif [[ "$type" == file && ! -f "${!name}" || "$type" == directory && ! -d "${!name}" ]]; then
        echo "$name must point to an existing $type" >&2
        exit 2
    fi
}

run() {
    printf ' %q' "$@"
    printf '\n'
    if (( ! dry_run )); then "$@"; fi
}

require_input NANOCHAT_BASE_DIR output
require_input NANOCHAT_DATA_DIR directory
if [[ -n "${NANOCHAT_TOKENIZER_DIR:-}" ]]; then
    require_input NANOCHAT_TOKENIZER_DIR directory
else
    require_input NANOCHAT_CORPUS_MANIFEST file
    require_input NANOCHAT_TOKENIZER_AUDIT file
fi
gate_args=()
if [[ -n "${NANOCHAT_TOKENIZER_EVAL_MANIFEST:-}" ]]; then
    require_input NANOCHAT_TOKENIZER_EVAL_MANIFEST file
    gate_args+=(--eval-manifest "$NANOCHAT_TOKENIZER_EVAL_MANIFEST")
elif [[ "$NANOCHAT_TOKENIZER_TYPE" == bpe ]]; then
    require_input NANOCHAT_TOKENIZER_EVAL_MANIFEST file
fi
math_args=()
case "${NANOCHAT_REQUIRE_MATH_CONTEXT:-0}" in
    0) ;;
    1) math_args+=(--require-math-context) ;;
    *) echo 'NANOCHAT_REQUIRE_MATH_CONTEXT must be 0 or 1' >&2; exit 2 ;;
esac
if [[ -n "${NANOCHAT_BASE_AUDIT:-}" ]]; then
    require_input NANOCHAT_BASE_AUDIT file
else
    require_input NANOCHAT_CONTAMINATION_REFERENCE file
fi

sft_args=()
dialogue_input="${NANOCHAT_DIALOGUE_INPUT:-}"
dialogue_val_input="${NANOCHAT_DIALOGUE_VAL_INPUT:-}"
if [[ "$mode" == chat ]]; then
    if [[ -n "$dialogue_input" && -z "$dialogue_val_input" || -z "$dialogue_input" && -n "$dialogue_val_input" ]]; then
        echo "Set both NANOCHAT_DIALOGUE_INPUT and NANOCHAT_DIALOGUE_VAL_INPUT" >&2
        exit 2
    fi
    if [[ -z "$dialogue_input" && -z "${NANOCHAT_SFT_MIXTURE:-}" ]]; then
        if (( dry_run )); then
            NANOCHAT_SFT_MIXTURE=/example/NANOCHAT_SFT_MIXTURE
        else
            echo "Set both dialogue paths or NANOCHAT_SFT_MIXTURE for SFT training" >&2
            exit 2
        fi
    fi
    if [[ -n "$dialogue_input" ]]; then
        if [[ -n "${NANOCHAT_SFT_MIXTURE:-}" || -n "${NANOCHAT_SFT_AUDIT:-}" ]]; then
            echo "NANOCHAT_DIALOGUE_INPUT prepares and audits its own local SFT data" >&2
            exit 2
        fi
        require_input NANOCHAT_DIALOGUE_INPUT file
        require_input NANOCHAT_DIALOGUE_VAL_INPUT file
    fi
    if [[ -n "${NANOCHAT_SFT_MIXTURE:-}" ]]; then
        require_input NANOCHAT_SFT_MIXTURE file
        sft_args+=(--sft-mixture-config "$NANOCHAT_SFT_MIXTURE")
    fi
    if [[ -n "${NANOCHAT_SFT_AUDIT:-}" ]]; then
        require_input NANOCHAT_SFT_AUDIT file
        sft_args+=(--data-audit-report "$NANOCHAT_SFT_AUDIT")
    fi
fi

export NANOCHAT_BASE_DIR
run mkdir -p -- "$(dirname -- "$NANOCHAT_BASE_DIR")"
run mkdir -- "$NANOCHAT_BASE_DIR"
run mkdir -- "$NANOCHAT_BASE_DIR/.launcher"
tokenizer_dir="$NANOCHAT_BASE_DIR/$tokenizer_slot"
report_dir="$NANOCHAT_BASE_DIR/.launcher"
if [[ -n "$dialogue_input" && "$mode" == chat ]]; then
    dialogue_dir="$NANOCHAT_BASE_DIR/dialogue"
    run "$python_bin" -m data.sft.prepare_dialogue_sft --train-input "$dialogue_input" --val-input "$dialogue_val_input" \
        --output-dir "$dialogue_dir" --source-format "${NANOCHAT_DIALOGUE_FORMAT:-auto}"
    run "$python_bin" -m scripts.evaluation.sft_audit --train "$dialogue_dir/train.jsonl" \
        --val "$dialogue_dir/val.jsonl" --output "$report_dir/dialogue-audit.json"
    sft_args+=(--local-sft-train "$dialogue_dir/train.jsonl"
        --local-sft-val "$dialogue_dir/val.jsonl" --data-audit-report "$report_dir/dialogue-audit.json")
fi
if [[ -n "${NANOCHAT_TOKENIZER_DIR:-}" ]]; then
    run "$python_bin" -m scripts.tokenizer.reuse_tokenizer --source "$NANOCHAT_TOKENIZER_DIR" \
        --output "$tokenizer_dir" "${reuse_vocab_args[@]}"
else
    run "$python_bin" -m scripts.tokenizer.tok_train --data-dir "$NANOCHAT_DATA_DIR" \
        --corpus-manifest "$NANOCHAT_CORPUS_MANIFEST" --data-audit-report "$NANOCHAT_TOKENIZER_AUDIT" \
        --tokenizer-type "$NANOCHAT_TOKENIZER_TYPE" --vocab-size "$vocab" --max-chars "$chars" --output-dir "$tokenizer_dir"
fi
run "$python_bin" -m scripts.evaluation.tok_eval --tokenizer-dir "$tokenizer_dir" \
    --data-dir "$NANOCHAT_DATA_DIR" --output "$report_dir/tokenizer.json" "${math_args[@]}"
if [[ "$NANOCHAT_TOKENIZER_TYPE" == word ]]; then
    gate_args+=(--roundtrip-only)
else
    gate_args+=(--expected-vocab-size "$vocab")
fi
run "$python_bin" -m scripts.evaluation.tok_eval_gate --tokenizer-dir "$tokenizer_dir" \
    --output "$report_dir/tokenizer-gate.json" "${gate_args[@]}" "${math_args[@]}"

base_audit="${NANOCHAT_BASE_AUDIT:-$report_dir/base-audit.json}"
if [[ -z "${NANOCHAT_BASE_AUDIT:-}" ]]; then
    run "$python_bin" -m scripts.evaluation.pretrain_data_audit --data-dir "$NANOCHAT_DATA_DIR" \
        --audit-mode full --max-similarity-docs-per-split 0 \
        --benchmark-file "$NANOCHAT_CONTAMINATION_REFERENCE" --tokenizer-dir "$tokenizer_dir" \
        --p0 --output "$base_audit"
fi

distributed=("$python_bin")
if (( workers > 1 )); then
    distributed+=(-m torch.distributed.run --standalone --nproc-per-node "$workers")
fi
total_batch=$((tokens_per_rank * workers))
eval_tokens=$((tokens_per_rank / accumulation * workers * 8))
train_args=(--device-type "$device" --attention-backend "$attention_backend" "${runtime_args[@]}"
    --device-batch-size "$batch" --total-batch-size "$total_batch" --eval-tokens "$eval_tokens"
    --max-seq-len "$seq" --run dummy)

train_base() {
    local tag="$1" model_depth="$2"
    shift 2
    run "${distributed[@]}" -m scripts.base.base_train --model-tag "$tag" --depth "$model_depth" \
        --head-dim "$head_dim" --no-tie-embedding "${base_model_args[@]}" "${train_args[@]}" --data-dir "$NANOCHAT_DATA_DIR" \
        --data-audit-report "$base_audit" --core-metric-every -1 --sample-every -1 \
        --no-final-core-metric --no-final-sample "$@"
    run "${distributed[@]}" -m scripts.evaluation.base_eval --model-tag "$tag" \
        --device-type "$device" --device-batch-size "$batch" --split-tokens "$eval_tokens" \
        --data-dir "$NANOCHAT_DATA_DIR" --eval bpb --output "$report_dir/$tag.json"
}

case "$mode" in
    chat)
        train_base "$profile" "$depth" --num-iterations "$steps"
        run "${distributed[@]}" -m scripts.sft.chat_sft "${train_args[@]}" \
            --model-source base --model-tag "$profile" --output-model-tag "$profile" \
            --load-optimizer 0 --num-iterations "$sft_steps" --chatcore-every -1 "${sft_args[@]}"
        if [[ -n "$dialogue_input" ]]; then
            run "$python_bin" -m scripts.evaluation.dialogue_eval --model-tag "$profile" \
                --input "$dialogue_dir/val.jsonl" --device-type "$device" \
                --output "$report_dir/dialogue-generation.json"
        elif [[ -n "${NANOCHAT_CHAT_EVAL_TASKS:-}" ]]; then
            run "$python_bin" -m scripts.evaluation.chat_eval --source sft --model-tag "$profile" \
                --task-name "$NANOCHAT_CHAT_EVAL_TASKS" \
                --device-type "$device" --batch-size "$batch" --max-problems 16 \
                --max-new-tokens 64 --output "$report_dir/chat.json"
        fi
        ;;
    miniseries)
        for depth in 12 14 16 18 20 22 24 26; do
            train_base "miniseries-d$depth" "$depth" --target-tokens-per-param 10.5
        done
        ;;
    scaling_laws)
        for flops in 1e18 2.15e18 4.64e18 1e19; do
            for depth in 10 12 14 16 18 20; do
                train_base "scaling-${flops}-d$depth" "$depth" --target-flops "$flops"
            done
        done
        ;;
esac
