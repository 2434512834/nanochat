#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

case ${1:-} in
    ablation)
        exec bash runs/4060_full.sh "$@"
        ;;
    sum|addition2|addition)
        exec "${NANOCHAT_4060_PYTHON:-.venv/bin/python}" -m experiments.arithmetic "$@"
        ;;
    ?*)
        printf 'Unknown command %s. Use runs/4060_full.sh for text curriculum options.\n' "$1" >&2
        exit 2
        ;;
esac

fail() { printf '%s\n' "$*" >&2; exit 1; }
stage() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }

profile=${NANOCHAT_4060_PROFILE:-smoke}
accept_args=()
sft_holdout_args=()
case "${NANOCHAT_VERIFY_RL_HOLDOUT:-0}" in
    0) ;;
    1) sft_holdout_args+=(--verify-rl-holdout) ;;
    *) fail 'NANOCHAT_VERIFY_RL_HOLDOUT must be 0 or 1.' ;;
esac
case "$profile" in
    formal)
        [[ -n ${BASE_STEPS:-} && -n ${SFT_STEPS:-} ]] || fail 'Formal training requires explicit BASE_STEPS and SFT_STEPS.'
        [[ -n ${NANOCHAT_4060_QUALITY_POLICY:-} && -n ${NANOCHAT_4060_SPLIT_AUDIT_REPORT:-} && -n ${NANOCHAT_4060_EVAL_SUITE:-} ]] || fail 'Formal training requires a quality policy, split audit and sealed suite.'
        accept_args+=(--require-quality)
        ;;
    smoke) ;;
    *) fail 'NANOCHAT_4060_PROFILE must be smoke or formal.' ;;
esac
if [[ -n ${NANOCHAT_4060_RUN_DIR:-} ]]; then
    run_dir=$NANOCHAT_4060_RUN_DIR
else
    run_root=${NANOCHAT_4060_ROOT:-"$PWD/dev-ignore/4060"}
    mkdir -p -- "$run_root"
    run_dir=$(mktemp -d -- "$run_root/lccc-d2-XXXXXXXX")
fi
base_steps=${BASE_STEPS:-20}
sft_steps=${SFT_STEPS:-8}
[[ $base_steps =~ ^[1-9][0-9]*$ && $sft_steps =~ ^[1-9][0-9]*$ ]] || fail 'BASE_STEPS and SFT_STEPS must be positive integers.'
budget_args=()
campaign_budget_args=()
if [[ -n ${NANOCHAT_GPU_BUDGET_HOURS:-} ]]; then
    campaign_budget_args=(--gpu-budget-hours="$NANOCHAT_GPU_BUDGET_HOURS")
    budget_args=(--gpu-budget-hours="$NANOCHAT_GPU_BUDGET_HOURS"
                 --budget-reserve-seconds="${NANOCHAT_BUDGET_RESERVE_SECONDS:-300}"
                 --budget-expected-step-seconds="${NANOCHAT_BUDGET_EXPECTED_STEP_SECONDS:-300}")
fi
convert_config_args=(--session-isolation)
convert_config_sha=none
if [[ -n ${NANOCHAT_4060_CONVERT_CONFIG:-} ]]; then
    convert_config=$(realpath -e -- "$NANOCHAT_4060_CONVERT_CONFIG")
    [[ -f $convert_config ]] || fail 'NANOCHAT_4060_CONVERT_CONFIG must name a YAML file.'
    convert_config_sha=$(sha256sum "$convert_config" | cut -d' ' -f1)
    convert_config_args+=(--config="$convert_config")
fi

inference_prompt=${CHAT_PROMPT:-你好，今天过得怎么样？}

mkdir -p -- "$run_dir"
NANOCHAT_BASE_DIR=$(realpath -e -- "$run_dir")
export NANOCHAT_BASE_DIR
export NANOCHAT_TRAIN_DTYPE=bfloat16 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export UV_LINK_MODE=${UV_LINK_MODE:-copy}
exec 9>"$NANOCHAT_BASE_DIR/.run.lock"
flock -n 9 || fail "A 4060 run is already using $NANOCHAT_BASE_DIR."
exec > >(tee -a "$NANOCHAT_BASE_DIR/run.log") 2>&1

stage 'Prepare the CUDA environment'
if [[ -n ${NANOCHAT_4060_PYTHON:-} ]]; then
    # Keep a virtualenv interpreter's symlink so Python still reads pyvenv.cfg.
    python="$(realpath -e -- "$(dirname -- "$NANOCHAT_4060_PYTHON")")/$(basename -- "$NANOCHAT_4060_PYTHON")"
    [[ -x $python ]] || fail 'NANOCHAT_4060_PYTHON must name an executable Python environment.'
    convert_python=("$python")
    if ! "$python" -c 'import ijson' 2>/dev/null; then
        uv=$(command -v uv || true)
        [[ -n $uv ]] || uv="$HOME/.local/bin/uv"
        [[ -x $uv ]] || fail 'LCCC JSON conversion needs ijson. Install data/requirements.txt or provide uv.'
        convert_python=("$uv" run --no-project --with-requirements data/requirements.txt python)
    fi
else
    uv=$(command -v uv || true)
    [[ -n $uv ]] || uv="$HOME/.local/bin/uv"
    [[ -x $uv ]] || fail 'Install uv or set NANOCHAT_4060_PYTHON to the prepared CUDA environment.'
    "$uv" sync --frozen --extra gpu --extra fa2 --inexact
    python="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
    convert_python=("$uv" run --no-project --with-requirements data/requirements.txt python)
fi

run_yaml=$(realpath -e -- "${NANOCHAT_4060_CONFIG:-runs/4060.yaml}")
config_values=$("$python" - "$run_yaml" <<'PY'
from pathlib import Path
import sys

import yaml

from nanochat.gpt import FFN_ACTIVATIONS
from nanochat.ffn import resolve_ffn_width
from nanochat.flash_attention import ATTENTION_BACKENDS
from nanochat.tokenizer_config import TokenizerTrainingConfig
from nanochat.training_config import head_layout

path = Path(sys.argv[1])
try:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    data, tokenizer, model, evaluation = (
        config[key] for key in ("data", "tokenizer", "model", "evaluation")
    )
    paths = (data["source_dir"], data["parquet_output_dir"])
    if any(not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value for value in paths):
        raise ValueError("dataset paths must be nonempty, single-line strings")
    tokenizer = TokenizerTrainingConfig.from_mapping(tokenizer)
    sizes = (tokenizer.vocab_size, tokenizer.max_chars, model["depth"],
             model["aspect_ratio"], model["head_dim"], model["context"], evaluation["tokens"])
    if any(type(value) is not int or value <= 0 for value in sizes):
        raise ValueError("token and model sizes must be positive integers")
    vocab, max_chars, depth, aspect, head, context, eval_tokens = sizes
    if context < 2 or eval_tokens < context or eval_tokens % context:
        raise ValueError("evaluation tokens must be a multiple of the training context (at least 2)")
    attention, ffn = model["attention"], model["ffn_activation"]
    kv_heads = {"mha": None, "gqa-2": 2, "gqa-4": 4}[attention]
    width, query_heads, _ = head_layout(depth, aspect, head, kv_heads)
    if kv_heads is not None and query_heads == kv_heads:
        raise ValueError("GQA requires more query heads than KV heads")
    if ffn not in FFN_ACTIVATIONS:
        raise ValueError(f"unknown FFN activation: {ffn!r}")
    resolve_ffn_width(width, ffn, expansion=model.get("ffn_expansion"),
                      hidden=model.get("ffn_hidden_dim"), align=model.get("ffn_align", 128))
    ffn_args = [f"--{key.replace('_','-')}={model[key]}"
                for key in ("ffn_expansion", "ffn_hidden_dim", "ffn_align") if model.get(key) is not None]
    backend = model.get("attention_backend", "sdpa")
    if backend not in ATTENTION_BACKENDS:
        raise ValueError(f"unknown attention backend: {backend!r}")
    isolate = model.get("independent_documents", True)
    if type(isolate) is not bool:
        raise ValueError("independent_documents must be a boolean")
    if "reset_document_positions" in model:
        raise ValueError("Remove the retired reset_document_positions field")
    sft_eval = tuple(evaluation.get(key, default) for key, default in (
        ("sft_every", 2), ("sft_min_examples", 16), ("sft_min_targets", 512),
        ("sft_min_task_examples", 8), ("sft_early_stop_patience", 0),
    ))
    if (any(type(value) is not int or value < 1 for value in sft_eval[:-1])
            or type(sft_eval[-1]) is not int or sft_eval[-1] < 0):
        raise ValueError("invalid SFT evaluation cadence, thresholds, or early-stopping patience")
    sft = config.get("sft", {})
    if not isinstance(sft, dict):
        raise ValueError("sft must contain configuration fields")
    sparse_capacity = sft.get("sparse_lm_head_capacity", 0)
    if type(sparse_capacity) is not int or not 0 <= sparse_capacity < context:
        raise ValueError("SFT sparse LM Head capacity must be nonnegative and smaller than context")
except (KeyError, TypeError, ValueError, yaml.YAMLError) as error:
    raise SystemExit(f"{path}: {error}") from error
print(*paths, vocab, max_chars, depth, aspect, head, context, eval_tokens, attention, ffn, backend,
      int(isolate), *sft_eval, sparse_capacity, *ffn_args, sep="\n")
PY
) || fail 'Invalid 4060 YAML configuration.'
mapfile -t config <<<"$config_values"
source_dir=$(realpath -e -- "${LCCC_SOURCE_DIR:-${config[0]}}") || fail 'Set LCCC_SOURCE_DIR to the existing LCCC source directory.'
[[ -d $source_dir && -r $source_dir && -x $source_dir ]] || fail "Cannot read source directory $source_dir"
output_root=$(realpath -m -- "${PARQUET_OUTPUT_DIR:-${config[1]}}")
parquet_dir="$output_root/lccc_base"
vocab_size=${config[2]} tokenizer_max_chars=${config[3]}
depth=${config[4]} aspect_ratio=${config[5]} head_dim=${config[6]}
context=${config[7]} eval_tokens=${config[8]}
stage "Profile $profile, planned token positions BASE=$((base_steps * context)) SFT=$((sft_steps * context)) before masking"
attention=${config[9]} ffn_activation=${config[10]}
requested_backend=${config[11]}
isolate=${config[12]}
sft_eval_every=${config[13]} sft_min_examples=${config[14]} sft_min_targets=${config[15]}
sft_min_task_examples=${config[16]} sft_early_stop_patience=${config[17]}
sft_sparse_capacity=${config[18]}
ffn_args=("${config[@]:19}")
base_document_arg=--no-independent-documents
if (( isolate )); then base_document_arg=--independent-documents; fi
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
elif [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
    /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
backend=$("$python" - "$depth" "$aspect_ratio" "$head_dim" "$context" "$attention" "$requested_backend" <<'PY'
import sys
import torch

from nanochat.flash_attention import preflight_attention_backend, resolve_attention_backend
from nanochat.training_config import head_layout

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with BF16 is required for the 4060 run.")
depth, aspect, head, context = map(int, sys.argv[1:5])
attention, requested = sys.argv[5:]
_, query_heads, kv_heads = head_layout(depth, aspect, head, {"gqa-2": 2, "gqa-4": 4}.get(attention))
device = torch.device("cuda")
backend = resolve_attention_backend(device, torch.bfloat16, head, requested=requested)
preflight_attention_backend(
    backend, device, torch.bfloat16, head, query_heads, kv_heads, [(-1, 0)],
    batch_size=1, sequence_len=context,
)
print(backend.name)
PY
) || fail 'CUDA attention preflight failed.'
model_tag="lccc-d${depth}-${attention}-${ffn_activation}-${backend}"
stage "CUDA attention ${attention} uses ${backend}"

if [[ ! -f $parquet_dir/manifest.json ]]; then
    stage 'Convert LCCC to Parquet with text and dialogue turns'
    "${convert_python[@]}" -m data.cli convert \
        "${convert_config_args[@]}" --dataset-path "$source_dir" --output-dir "$output_root" --workers 3 --preserve-turns \
        >"$NANOCHAT_BASE_DIR/convert.log" 2>&1 || {
            tail -n 30 "$NANOCHAT_BASE_DIR/convert.log" >&2
            fail 'LCCC conversion failed.'
        }
else
    stage "Verify source bytes, settings, and existing LCCC Parquet at $parquet_dir"
    "${convert_python[@]}" -m data.cli convert \
        "${convert_config_args[@]}" --dataset-path "$source_dir" --output-dir "$output_root" --workers 3 --preserve-turns --reuse-existing \
        >"$NANOCHAT_BASE_DIR/convert.log" 2>&1 || {
            tail -n 30 "$NANOCHAT_BASE_DIR/convert.log" >&2
            fail 'LCCC source or converted data changed; use a new output version.'
        }
fi

dataset_hash=$("$python" - "$parquet_dir" "$source_dir" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
from data.parquet.quality import remaining_cross_split_count

root, source = map(Path, sys.argv[1:])
manifest_bytes = (root / "manifest.json").read_bytes()
manifest = json.loads(manifest_bytes)
if Path(manifest["source"]).resolve() != source:
    raise SystemExit(f"{root} was built from a different LCCC source.")
exact_report = manifest.get("quality_report", {}).get("exact_duplicates")
if not isinstance(exact_report, dict) or exact_report.get("policy") != manifest.get("duplicate_policy"):
    raise SystemExit("LCCC exact duplicate report disagrees with its conversion policy.")
remaining_cross_split = remaining_cross_split_count(exact_report)
if not exact_report.get("session_isolation"):
    raise SystemExit("LCCC training requires session_isolation: true and a fresh Parquet version.")
if remaining_cross_split != 0:
    raise SystemExit(f"LCCC retains {remaining_cross_split!r} exact cross-split duplicates; "
                     "publish a corrected data version before training.")
signature = hashlib.sha256(manifest_bytes)
for split in ("train", "val", "test"):
    entry = manifest["splits"][split]
    paths = sorted((root / split).rglob("*.parquet"))
    if not paths or [path.relative_to(root).as_posix() for path in paths] != sorted(entry["shards"]):
        raise SystemExit(f"Invalid LCCC Parquet shards for {split}: {root}")
    rows = 0
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            if not {"text", "turns"}.issubset(parquet.schema_arrow.names):
                raise SystemExit(f"{path} needs LCCC Parquet converted with --preserve-turns.")
            rows += parquet.metadata.num_rows
        signature.update(path.relative_to(root).as_posix().encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                signature.update(chunk)
    if rows <= 0 or rows != entry["rows"]:
        raise SystemExit(f"Invalid row count for {split}: {rows}")
    print(f"LCCC {split}: {rows:,} records in {len(paths)} shards", file=sys.stderr)
print(signature.hexdigest())
PY
)

config_file="$NANOCHAT_BASE_DIR/run-settings.txt"
base_checkpoint_dir="$NANOCHAT_BASE_DIR/base_checkpoints/$model_tag"
sft_checkpoint_dir="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$model_tag"
if [[ -d $base_checkpoint_dir || -d $sft_checkpoint_dir ]]; then
    [[ -f $config_file && -f $NANOCHAT_BASE_DIR/tokenizer.sha256 ]] || fail 'Checkpoints exist but their run settings or tokenizer checksum is missing.'
fi
tokenizer_policies=$("$python" - "$run_yaml" <<'PY'
from dataclasses import asdict
from hashlib import sha256
import json
import sys

from nanochat.tokenizer import SPLIT_PATTERN, tokenizer_behavior
from nanochat.tokenizer_config import TokenizerTrainingConfig

policy = TokenizerTrainingConfig.from_yaml(sys.argv[1])
identity = dict(asdict(policy), behavior=tokenizer_behavior(policy.mode))
print(sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest())
print(sha256(SPLIT_PATTERN.encode()).hexdigest()
      if (policy.mode, policy.doc_cap, policy.seed) == ("bpe", 10000, 42) else "none")
PY
)
mapfile -t tokenizer_identity <<<"$tokenizer_policies"
tokenizer_policy_hash=${tokenizer_identity[0]} tokenizer_legacy_hash=${tokenizer_identity[1]}
source_sha=$("$python" -c 'from nanochat.run_identity import source_fingerprint; print(source_fingerprint(".")["sha256"])')
dependency_sha=$(sha256sum uv.lock | cut -d' ' -f1)
suite=${NANOCHAT_4060_EVAL_SUITE:-eval/zh_capability_dev_v1.jsonl}
if [[ -n ${NANOCHAT_4060_QUALITY_POLICY:-} && -z ${NANOCHAT_4060_EVAL_SUITE:-} ]]; then
    fail 'A quality policy requires an explicit sealed NANOCHAT_4060_EVAL_SUITE.'
fi
suite=$(realpath -e -- "$suite")
if [[ $profile == formal ]]; then
    for development in eval/zh_capability_dev_v1.jsonl eval/zh_transfer_dev_v1.jsonl; do
        if cmp -s -- "$suite" "$development"; then
            fail 'Formal training cannot use the development suite as a sealed test.'
        fi
    done
fi
suite_sha=$(sha256sum "$suite" | cut -d' ' -f1)
split_audit_args=()
split_audit_sha=none
if [[ -n ${NANOCHAT_4060_QUALITY_POLICY:-} && -z ${NANOCHAT_4060_SPLIT_AUDIT_REPORT:-} ]]; then
    fail 'A quality policy requires NANOCHAT_4060_SPLIT_AUDIT_REPORT for the training dataset.'
fi
if [[ -n ${NANOCHAT_4060_SPLIT_AUDIT_REPORT:-} ]]; then
    split_audit=$(realpath -e -- "$NANOCHAT_4060_SPLIT_AUDIT_REPORT")
    split_audit_sha=$(sha256sum "$split_audit" | cut -d' ' -f1)
    split_audit_args=(--split-audit-report="$split_audit")
fi
quality_policy_args=()
if [[ -n ${NANOCHAT_4060_QUALITY_POLICY:-} ]]; then
    quality_policy=$(realpath -e -- "$NANOCHAT_4060_QUALITY_POLICY")
    quality_policy_args=(--quality-policy="$quality_policy")
    "$python" - "$quality_policy" "$suite_sha" <<'PY'
import json
from pathlib import Path
import sys
policy = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if policy.get("suite_sha256") != sys.argv[2]:
    raise SystemExit("The sealed suite does not match the quality policy SHA256")
PY
fi
plan=$("$python" -m scripts.dense_budget "$run_yaml" "$NANOCHAT_BASE_DIR" "$base_steps" "$sft_steps")
read -r base_save sft_save params versions required <<<"$plan"
base_eval=$((base_save == 5 ? 10 : base_save))
stage "Checkpoint estimate: $params parameters, $versions versions including staging, $required bytes with reserve"
settings=$(printf '%s\n' "$parquet_dir" "$dataset_hash" "d$depth/aspect$aspect_ratio/head$head_dim/context$context" \
    "save-base-$base_save/sft-$sft_save/base-eval-$base_eval/timer-off" \
    "attention-$attention/backend-$backend/ffn-$ffn_activation/eval-tokens-$eval_tokens" \
    "documents-isolate-$isolate/reset-positions-0" \
    "sft-eval-every-$sft_eval_every/min-examples-$sft_min_examples/min-targets-$sft_min_targets/min-task-examples-$sft_min_task_examples/patience-$sft_early_stop_patience" \
    "sft-sparse-lm-head-$sft_sparse_capacity" \
    "tokenizer-policy-$tokenizer_policy_hash" \
    "tokenizer-$vocab_size/$tokenizer_max_chars" "base-$base_steps/sft-$sft_steps" "suite-$suite_sha" \
    "split-audit-$split_audit_sha" \
    "dependency-$dependency_sha" "budget-${NANOCHAT_GPU_BUDGET_HOURS:-none}" \
    "reserve-${NANOCHAT_BUDGET_RESERVE_SECONDS:-300}" \
    "expected-step-${NANOCHAT_BUDGET_EXPECTED_STEP_SECONDS:-300}")
if [[ $profile == formal ]]; then
    settings+=$'\nprofile-formal'
fi
if (( ${#sft_holdout_args[@]} )); then
    settings+=$'\nverify-rl-holdout'
fi
if (( ${#ffn_args[@]} )); then
    settings+=$'\n'"ffn-options-${ffn_args[*]}"
fi
if [[ $convert_config_sha != none ]]; then
    settings+=$'\n'"convert-config-$convert_config_sha"
fi
if [[ -f $config_file ]]; then
    previous_settings=$(<"$config_file")
    legacy_settings=${settings/tokenizer-policy-$tokenizer_policy_hash/tokenizer-pattern-$tokenizer_legacy_hash}
    if [[ $previous_settings != "$settings" && ( $tokenizer_legacy_hash == none || $previous_settings != "$legacy_settings" ) ]]; then
        fail 'Dataset or run settings changed. Set NANOCHAT_4060_RUN_DIR to a new directory.'
    fi
else
    printf '%s\n' "$settings" >"$config_file.tmp"
    mv -- "$config_file.tmp" "$config_file"
fi

tokenizer_dir=$("$python" -c 'from nanochat.tokenizer import get_tokenizer_dir; print(get_tokenizer_dir())')
export NANOCHAT_TOKENIZER_DIR="$tokenizer_dir"
tokenizer_args=(--config "$run_yaml" --dataset-path "$parquet_dir" --output-dir "$tokenizer_dir")
if [[ -f $NANOCHAT_BASE_DIR/tokenizer.sha256 ]]; then
    stage 'Reuse the verified tokenizer'
    [[ -f $tokenizer_dir/tokenizer.json ]] || fail 'This run uses a historical tokenizer. Migrate its trusted artifact into a new run directory.'
    grep -q '  tokenizer.json$' "$NANOCHAT_BASE_DIR/tokenizer.sha256" || fail 'The saved tokenizer checksum must bind tokenizer.json.'
    (cd -- "$tokenizer_dir" && sha256sum --check --status "$NANOCHAT_BASE_DIR/tokenizer.sha256") ||
        fail 'The saved tokenizer changed or is incomplete.'
    "$python" -m scripts.tok_train "${tokenizer_args[@]}"
else
    stage 'Train the LCCC tokenizer'
    "$python" -m scripts.tok_train "${tokenizer_args[@]}"
    (cd -- "$tokenizer_dir" && sha256sum tokenizer.json token_bytes.pt) >"$NANOCHAT_BASE_DIR/tokenizer.sha256.tmp"
    mv -- "$NANOCHAT_BASE_DIR/tokenizer.sha256.tmp" "$NANOCHAT_BASE_DIR/tokenizer.sha256"
fi
if [[ $profile == formal ]]; then
    "$python" -m scripts.pretraining_audit --dataset "$parquet_dir" --tokenizer "$tokenizer_dir" \
        --context "$context" --check-lccc-splits --output "$NANOCHAT_BASE_DIR/pretraining-audit.json"
fi
settings_sha=$(sha256sum "$config_file" | cut -d' ' -f1)
tokenizer_sha=$("$python" - "$vocab_size" "$tokenizer_dir" <<'PY'
import sys
from nanochat.tokenizer import get_tokenizer
from nanochat.checkpoint_manager import tokenizer_sha256

tokenizer = get_tokenizer(sys.argv[2])
if tokenizer.get_vocab_size() != int(sys.argv[1]):
    raise SystemExit(f"Expected vocabulary {sys.argv[1]}, trained {tokenizer.get_vocab_size()}. "
                     "Check corpus diversity and tokenizer.max_chars before starting a new run.")
print(tokenizer_sha256(tokenizer))
PY
)
export NANOCHAT_TOKENIZER_SHA256="$tokenizer_sha"
if [[ ! -f $NANOCHAT_BASE_DIR/tokenizer-eval.done ]]; then
    stage 'Evaluate the tokenizer'
    "$python" -m eval.tok_eval --only-ours --splits val --dataset-path "$parquet_dir" \
        --tokenizer-dir "$tokenizer_dir" --tokenizer-sha256 "$tokenizer_sha"
    touch -- "$NANOCHAT_BASE_DIR/tokenizer-eval.done"
fi
run_id=$("$python" -m scripts.campaign init --run-dir "$NANOCHAT_BASE_DIR" \
    --mode="${NANOCHAT_4060_MODE:-auto}" --model-tag="$model_tag" \
    --base-steps="$base_steps" --sft-steps="$sft_steps" \
    --settings-sha256="$settings_sha" --dataset-sha256="$dataset_hash" \
    --tokenizer-sha256="$tokenizer_sha" --source-sha256="$source_sha" \
    "${quality_policy_args[@]}" "${campaign_budget_args[@]}")
export NANOCHAT_RUN_ID=$run_id NANOCHAT_DATASET_SHA256=$dataset_hash
stage "Campaign run_id $run_id in $NANOCHAT_BASE_DIR"

gpu_args=(--device-type=cuda --attention-backend="$backend" --model-tag="$model_tag")
previous_route=
for ((transition=0; transition<12; transition++)); do
    route=$("$python" -m scripts.campaign next --run-dir "$NANOCHAT_BASE_DIR")
    [[ $route != "$previous_route" ]] || fail "Campaign made no progress at $route; inspect checkpoints and run_manifest.json."
    previous_route=$route
    read -r action action_step <<<"$route"
    case "$action" in
        base_train)
            resume=()
            if [[ $action_step != none ]]; then
                resume=(--resume-from-step="$action_step")
                stage "Resume BASE from verified step $action_step"
            else
                stage "Train fresh BASE for $base_steps updates"
            fi
            "$python" -m scripts.campaign charge --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=base --gpus=1 \
                --reserve-seconds="${NANOCHAT_BUDGET_RESERVE_SECONDS:-300}" \
                --expected-step-seconds="${NANOCHAT_BUDGET_EXPECTED_STEP_SECONDS:-300}" \
                -- "$python" -m scripts.base_train "${gpu_args[@]}" "${resume[@]}" --dataset-path "$parquet_dir" \
                "${budget_args[@]}" \
                --depth="$depth" --aspect-ratio="$aspect_ratio" --head-dim="$head_dim" \
                --attention="$attention" --ffn-activation="$ffn_activation" "${ffn_args[@]}" --window-pattern=L --max-seq-len="$context" \
                --reject-cross-split-duplicates "$base_document_arg" \
                --device-batch-size=1 --total-batch-size="$context" --num-iterations="$base_steps" \
                --warmup-steps=2 --timing-warmup-steps=2 --eval-every="$base_eval" --eval-tokens="$eval_tokens" \
                --core-metric-every=-1 --sample-every=-1 --save-every="$base_save" --save-every-seconds=0 \
                --run="${WANDB_RUN:-dummy}"
            ;;
        base_eval)
            stage "Evaluate BASE step $action_step on train, validation, and test"
            base_eval_args=("${gpu_args[@]}" --step="$action_step" --dataset-path "$parquet_dir" \
                --device-batch-size=1 --split-tokens="$eval_tokens" --eval=bpb --bpb-breakdown)
            "$python" -m scripts.campaign charge --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=base_eval --gpus=1 -- "$python" -m eval.base_eval "${base_eval_args[@]}"
            "$python" -m scripts.campaign charge --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=base_eval --gpus=1 -- "$python" -m eval.base_eval "${base_eval_args[@]}" --split=test
            base_report=$("$python" -m scripts.campaign find-base-report --run-dir "$NANOCHAT_BASE_DIR" --split=test)
            "$python" -m scripts.campaign record-eval --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=base_eval --report="$base_report"
            ;;
        chat_sft)
            sft_source=(--model-step="$base_steps")
            if [[ $action_step != none ]]; then
                sft_source=(--resume-step="$action_step")
                stage "Resume SFT from verified step $action_step"
            else
                stage "Fine-tune fresh SFT for up to $sft_steps updates"
            fi
            "$python" -m scripts.campaign charge --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=sft --gpus=1 \
                --reserve-seconds="${NANOCHAT_BUDGET_RESERVE_SECONDS:-300}" \
                --expected-step-seconds="${NANOCHAT_BUDGET_EXPECTED_STEP_SECONDS:-300}" \
                -- "$python" -m scripts.chat_sft \
                "${sft_holdout_args[@]}" \
                "${gpu_args[@]}" "${sft_source[@]}" --sft-dataset-path "$parquet_dir" --reject-cross-split-duplicates \
                "${budget_args[@]}" \
                --isolate-conversations="$isolate" \
                --max-seq-len="$context" --device-batch-size=1 --total-batch-size="$context" \
                --num-iterations="$sft_steps" --eval-tokens="$eval_tokens" --sft-test-tokens="$eval_tokens" \
                --sparse-lm-head-capacity="$sft_sparse_capacity" \
                --eval-every="$sft_eval_every" --min-val-examples="$sft_min_examples" --min-val-targets="$sft_min_targets" \
                --min-val-task-examples="$sft_min_task_examples" --early-stop-patience="$sft_early_stop_patience" \
                --chatcore-every=-1 --save-every="$sft_save" --save-every-seconds=0 --run="${WANDB_RUN:-dummy}"
            ;;
        sft_eval)
            report_id=$("$python" -c 'from uuid import uuid4; print(uuid4().hex)')
            report="$NANOCHAT_BASE_DIR/eval/sft_dev_step${action_step}_${report_id}.json"
            stage "Run diagnostic Chinese development suite on SFT step $action_step"
            "$python" -m scripts.campaign charge --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=sft_eval --gpus=1 -- "$python" -m eval.fixed_eval \
                "${gpu_args[@]}" --source=sft --step="$action_step" \
                --suite="$suite" --suite-sha256="$suite_sha" --train-dataset-dir="$parquet_dir" \
                "${split_audit_args[@]}" \
                --max-new-tokens=64 --tools=off --output="$report"
            "$python" -m scripts.campaign record-eval --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=sft_eval --report="$report"
            ;;
        accept)
            stage 'Verify checkpoint restoration and publish campaign acceptance'
            "$python" -m scripts.campaign accept --run-dir "$NANOCHAT_BASE_DIR" "${accept_args[@]}"
            ;;
        done)
            break
            ;;
        *)
            fail "Unknown campaign action: $action"
            ;;
    esac
done
[[ $action == done ]] || fail 'Campaign exceeded its bounded transition count.'
sft_step=$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["checkpoints"]["sft"]["step"])' \
    "$NANOCHAT_BASE_DIR/acceptance.json")

if [[ ${PUBLIC_EVAL:-0} == 1 ]]; then
    stage 'Run optional public BASE and chat benchmarks'
    "$python" -m eval.base_eval "${gpu_args[@]}" --step="$base_steps" --eval=core,sample \
        --dataset-path="$parquet_dir" --device-batch-size=1 --split-tokens="$eval_tokens"
    "$python" -m eval.chat_eval "${gpu_args[@]}" --source=sft --step="$sft_step" --batch-size=1
fi

stage "Run inference from final SFT"
"$python" -m scripts.chat_cli "${gpu_args[@]}" \
    --source=sft --step="$sft_step" --prompt="$inference_prompt"
stage "4060 workflow complete. Logs and checkpoints: $NANOCHAT_BASE_DIR"

