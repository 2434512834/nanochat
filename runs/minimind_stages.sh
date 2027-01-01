#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: bash runs/minimind_stages.sh RAW_DIR WORK_DIR {zero|full} [--resume] [--prepare-only|--evaluate] [--prepare-rlaif [--rlaif-protected-questions FILE]]" >&2
    exit 2
fi
raw=$(realpath "$1")
work=$(realpath -m "$2")
profile=$3
shift 3
case "$profile" in
    mini) profile=zero ;;
    zero|full) ;;
    *) echo "Unknown MiniMind profile: $profile" >&2; exit 2 ;;
esac
resume=()
posttrain_sources=()
rlaif_questions=()
evaluate=0
prepare_only=0
while (( $# )); do
    case "$1" in
        --resume) resume=(--resume) ;;
        --evaluate) evaluate=1 ;;
        --prepare-only) prepare_only=1 ;;
        --prepare-rlaif) posttrain_sources=(--rlaif) ;;
        --rlaif-protected-questions)
            if (( $# < 2 )) || [[ ! -f "$2" ]]; then
                echo "--rlaif-protected-questions requires a local JSONL file" >&2
                exit 2
            fi
            rlaif_questions=(--protect-questions "$(realpath "$2")")
            shift
            ;;
        *) echo "Unknown workflow option: $1" >&2; exit 2 ;;
    esac
    shift
done
if (( prepare_only && evaluate )); then
    echo "--prepare-only cannot be combined with --evaluate" >&2
    exit 2
fi
if (( ${#rlaif_questions[@]} && ! ${#posttrain_sources[@]} )); then
    echo "--rlaif-protected-questions requires --prepare-rlaif" >&2
    exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
export MINIMIND_PYTHON="${MINIMIND_PYTHON:-$repo/.venv/bin/python}"
export MINIMIND_PROFILE="$profile"
export MINIMIND_TAG="${MINIMIND_TAG:-minimind-$profile-64m}"
export NANOCHAT_BASE_DIR="$(realpath -m "${NANOCHAT_BASE_DIR:-$work/checkpoints}")"
export HF_HOME="${HF_HOME:-$work/huggingface}"
device="${MINIMIND_DEVICE_TYPE:-cuda}"
attention_backend="${MINIMIND_ATTENTION_BACKEND:-sdpa}"
official="${MINIMIND_OFFICIAL_DIR:-$repo/../official}"

mkdir -p "$work"
exec {lock_fd}>"$work/.workflow.lock"
if ! flock -n "$lock_fd"; then
    echo "MiniMind workflow is already active in $work" >&2
    exit 1
fi
exec > >(tee -a "$work/stages.log") 2>&1

corpora=$("$MINIMIND_PYTHON" -m scripts.minimind_workflow sources "$raw" "$profile" "${posttrain_sources[@]}")
mapfile -t source < <(printf '%s\n' "$corpora")
"$MINIMIND_PYTHON" -m scripts.minimind_workflow bind "$work" "$profile" "$MINIMIND_TAG" \
    "$NANOCHAT_BASE_DIR" "${resume[@]}"

if [[ ! -e "$work/base" ]]; then
    "$MINIMIND_PYTHON" -m scripts.prepare_minimind "${source[0]}" --output "$work/base"
fi
"$MINIMIND_PYTHON" -m scripts.minimind_workflow verify-prepared "$work/base" "$(basename "${source[0]}")" \
    --binding "$work/base-data.sha256"

tokenizer_args=(--dataset-path "$work/base" --max-chars 128000000)
if [[ -n ${MINIMIND_TOKENIZER_TRAIN_DATA:-} ]]; then
    tokenizer_args=(--dataset-path "$MINIMIND_TOKENIZER_TRAIN_DATA"
                    --max-chars "${MINIMIND_TOKENIZER_CHARS:-64000000}"
                    --quota-field domain --quotas-json "${MINIMIND_TOKENIZER_QUOTAS:?Missing tokenizer quotas}")
fi
# tok_train verifies source and artifact digests on reuse and only fits a new output.
if ! "$MINIMIND_PYTHON" -m scripts.tok_train "${tokenizer_args[@]}" --vocab-size 6400 \
    --output-dir "$work/tokenizer" >> "$work/tokenizer.log" 2>&1; then
    echo "Tokenizer preparation or verification failed, see $work/tokenizer.log" >&2
    exit 1
fi
if [[ -f "$official/tokenizer.json" && ! -e "$work/tokenizer-audit.json" ]]; then
    "$MINIMIND_PYTHON" -m scripts.minimind_tokenizer_audit --tokenizer-dir "$work/tokenizer" \
        --validation-data "$work/base" --official-tokenizer "$official/tokenizer.json" \
        --output "$work/tokenizer-audit.json"
fi

run_stage() {
    local phase=$1 family=$2 model_tag=$3 parent_id=${4:-}
    local ref directory folder
    local -a identity=(--data-dir "$work/$family") train_options=()
    if [[ -n "$parent_id" ]]; then
        identity+=(--parent-id "$parent_id")
    fi
    ref=$("$MINIMIND_PYTHON" -m scripts.minimind_workflow final "$NANOCHAT_BASE_DIR" "$family" "$model_tag" \
        "$work/tokenizer" "${identity[@]}")
    if [[ -n "$ref" ]]; then
        echo "$phase already has a verified final checkpoint"
    else
        if [[ "$family" == base ]]; then
            folder=base_checkpoints
        else
            folder=chatsft_checkpoints
        fi
        directory="$NANOCHAT_BASE_DIR/$folder/$model_tag"
        if compgen -G "$directory/meta_*.json" > /dev/null; then
            if (( ${#resume[@]} == 0 )); then
                echo "Found an interrupted $phase stage, use --resume" >&2
                return 1
            fi
            train_options=(--resume)
        elif [[ -n "$parent_id" ]]; then
            train_options=(--init-checkpoint-id "$parent_id")
        fi
        if ! bash runs/minimind_64m.sh "$phase" "$work" --device-type="$device" --attention-backend="$attention_backend" \
            "${train_options[@]}" >> "$work/$phase.log" 2>&1; then
            echo "$phase failed, see $work/$phase.log" >&2
            return 1
        fi
        ref=$("$MINIMIND_PYTHON" -m scripts.minimind_workflow final "$NANOCHAT_BASE_DIR" "$family" "$model_tag" \
            "$work/tokenizer" "${identity[@]}")
        if [[ -z "$ref" ]]; then
            echo "$phase has no verified final checkpoint, see $work/$phase.log" >&2
            return 1
        fi
    fi
    IFS=$'\t' read -r step checkpoint_id checkpoint <<<"$ref"
}

if [[ ! -e "$work/sft" ]]; then
    "$MINIMIND_PYTHON" -m scripts.prepare_minimind "${source[1]}" --output "$work/sft" \
        --tokenizer-dir "$work/tokenizer" --context 768 > "$work/sft-data.log" 2>&1
fi
rows=$("$MINIMIND_PYTHON" -m scripts.minimind_workflow verify-prepared "$work/sft" "$(basename "${source[1]}")" \
    --tokenizer-dir "$work/tokenizer" --binding "$work/sft-data.sha256")
"$MINIMIND_PYTHON" - "$rows" <<'PY'
import json
import sys

rows = json.loads(sys.argv[1])
ordinary = any(rows.get(kind, {}).get("rows", 0) > 0 for kind in ("single_turn", "multi_turn"))
reasoning = any(rows.get(kind, {}).get("rows", 0) > 0 for kind in ("reasoning", "reasoning_tools"))
executable = any(rows.get(kind, {}).get("complete_tool_episodes", 0) > 0 for kind in ("tools", "reasoning_tools"))
if not (ordinary and reasoning and executable):
    raise ValueError(f"SFT lacks ordinary reply, reasoning, or complete executable tool coverage: {rows}")
print("VERIFIED SFT coverage:", rows)
PY

if (( ${#posttrain_sources[@]} )); then
    protection=(--protect-sft-val "$work/sft" "${rlaif_questions[@]}")
    if [[ ! -e "$work/rlaif" ]]; then
        "$MINIMIND_PYTHON" -m scripts.prepare_downloads "${source[2]}" --output "$work/rlaif" --rollout-only \
            "${protection[@]}" >> "$work/rlaif-data.log" 2>&1
    fi
    "$MINIMIND_PYTHON" -m scripts.minimind_workflow verify-rlaif "$work/rlaif" "${protection[@]}"
fi

if (( prepare_only )); then
    printf 'Verified MiniMind %s training inputs in %s\n' "$profile" "$work"
    exit 0
fi

run_stage base base "$MINIMIND_TAG"
run_stage sft sft "$MINIMIND_TAG-sft" "$checkpoint_id"
if [[ "$profile" == full ]]; then
    run_stage sft-second sft "$MINIMIND_TAG-sft-2" "$checkpoint_id"
fi
printf 'Final MiniMind %s checkpoint at step %s (%s)\n%s\n' "$profile" "$step" "$checkpoint_id" "$checkpoint"

if (( evaluate )); then
    baseline=(--baseline "$profile")
    if [[ -d "$official" ]]; then
        baseline+=(--baseline-dir "$official")
    fi
    if [[ "$profile" == zero ]]; then
        weights="${MINIMIND_ZERO_WEIGHTS:-$official/full_sft_zero_768.pth}"
        if [[ ! -f "$weights" ]]; then
            echo "Zero evaluation requires pinned local MiniMind Zero weights: $weights" >&2
            exit 1
        fi
        baseline+=(--baseline-weights "$weights")
    fi
    dialogue_data=configs/eval/minimind_dialogue.jsonl
    if [[ ! -e "$work/dialogue.json" && ! -L "$work/dialogue.json" ]]; then
        "$MINIMIND_PYTHON" -m scripts.minimind_eval "$checkpoint" --step "$step" --device "$device" \
            --output "$work/dialogue.json" "${baseline[@]}" --dialogue "$dialogue_data" \
            > "$work/dialogue.log" 2>&1
    fi
    "$MINIMIND_PYTHON" -m scripts.minimind_workflow verify-evaluation "$work/dialogue.json" "$profile" \
        "$checkpoint_id" "$step" --tokenizer-dir "$work/tokenizer" --dialogue "$dialogue_data"
    if [[ ! -e "$work/benchmark.json" && ! -L "$work/benchmark.json" ]]; then
        (
            eval_data=${MINIMIND_EVAL_DATA_DIR:-$repo/../benchmark-data}
            if [[ -f "$eval_data/READY" ]]; then
                cd "$eval_data"
                export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
                export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
            fi
            "$MINIMIND_PYTHON" -m scripts.minimind_eval "$checkpoint" --step "$step" --device "$device" \
                --output "$work/benchmark.json" "${baseline[@]}"
        ) > "$work/benchmark.log" 2>&1
    fi
    "$MINIMIND_PYTHON" -m scripts.minimind_workflow verify-evaluation "$work/benchmark.json" "$profile" \
        "$checkpoint_id" "$step" --tokenizer-dir "$work/tokenizer"
fi
