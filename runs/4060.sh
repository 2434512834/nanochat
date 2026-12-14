#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

fail() { printf '%s\n' "$*" >&2; exit 1; }
stage() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }

source_dir=$(realpath -e -- "${LCCC_SOURCE_DIR:-/mnt/d/LLM数据集/LCCC-base-split}")
output_root=$(realpath -m -- "${PARQUET_OUTPUT_DIR:-/mnt/d/data/nanochat}")
parquet_dir="$output_root/lccc_base"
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
convert_config_args=()
convert_config_sha=none
if [[ -n ${NANOCHAT_4060_CONVERT_CONFIG:-} ]]; then
    convert_config=$(realpath -e -- "$NANOCHAT_4060_CONVERT_CONFIG")
    [[ -f $convert_config ]] || fail 'NANOCHAT_4060_CONVERT_CONFIG must name a YAML file.'
    convert_config_sha=$(sha256sum "$convert_config" | cut -d' ' -f1)
    convert_config_args=(--config="$convert_config")
fi

context=512
eval_tokens=4096
model_tag=lccc-d2-fa2
inference_prompt=${CHAT_PROMPT:-你好，今天过得怎么样？}

mkdir -p -- "$run_dir"
NANOCHAT_BASE_DIR=$(realpath -e -- "$run_dir")
export NANOCHAT_BASE_DIR
export NANOCHAT_DTYPE=bfloat16 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export UV_LINK_MODE=${UV_LINK_MODE:-copy}
exec 9>"$NANOCHAT_BASE_DIR/.run.lock"
flock -n 9 || fail "A 4060 run is already using $NANOCHAT_BASE_DIR."
exec > >(tee -a "$NANOCHAT_BASE_DIR/run.log") 2>&1

uv=$(command -v uv || true)
[[ -n $uv ]] || uv="$HOME/.local/bin/uv"
[[ -x $uv ]] || fail 'uv is required in the WSL environment.'

stage 'Prepare the CUDA environment and verify FlashAttention-2'
"$uv" sync --frozen --extra gpu --inexact
python="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
if [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then
    /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
"$python" - <<'PY'
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with BF16 is required for the 4060 run.")
q = torch.randn(1, 2, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    scaled_dot_product_attention(q, q, q, is_causal=True).float().mean().backward()
torch.cuda.synchronize()
print(f"FlashAttention-2 forward/backward OK on {torch.cuda.get_device_name()} (PyTorch {torch.__version__}).")
PY

if [[ ! -f $parquet_dir/manifest.json ]]; then
    stage 'Convert LCCC to Parquet with text and dialogue turns'
    "$uv" run --no-project --with-requirements data/requirements.txt python -m data.cli convert \
        "${convert_config_args[@]}" --dataset-path "$source_dir" --output-dir "$output_root" --workers 3 --preserve-turns \
        >"$NANOCHAT_BASE_DIR/convert.log" 2>&1 || {
            tail -n 30 "$NANOCHAT_BASE_DIR/convert.log" >&2
            fail 'LCCC conversion failed.'
        }
else
    stage "Verify source bytes, settings, and existing LCCC Parquet at $parquet_dir"
    "$uv" run --no-project --with-requirements data/requirements.txt python -m data.cli convert \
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
tokenizer_pattern_hash=$("$python" -c 'from hashlib import sha256; from nanochat.tokenizer import SPLIT_PATTERN; print(sha256(SPLIT_PATTERN.encode()).hexdigest())')
source_sha=$("$python" -c 'from nanochat.run_identity import source_fingerprint; print(source_fingerprint(".")["sha256"])')
dependency_sha=$(sha256sum uv.lock | cut -d' ' -f1)
suite=${NANOCHAT_4060_EVAL_SUITE:-eval/zh_capability_dev_v1.jsonl}
if [[ -n ${NANOCHAT_4060_QUALITY_POLICY:-} && -z ${NANOCHAT_4060_EVAL_SUITE:-} ]]; then
    fail 'A quality policy requires an explicit sealed NANOCHAT_4060_EVAL_SUITE.'
fi
suite=$(realpath -e -- "$suite")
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
settings=$(printf '%s\n' "$parquet_dir" "$dataset_hash" "d2/head64/context$context" \
    "tokenizer-pattern-$tokenizer_pattern_hash" \
    "tokenizer-8192/2000000" "base-$base_steps/sft-$sft_steps" "suite-$suite_sha" \
    "split-audit-$split_audit_sha" \
    "dependency-$dependency_sha" "budget-${NANOCHAT_GPU_BUDGET_HOURS:-none}" \
    "reserve-${NANOCHAT_BUDGET_RESERVE_SECONDS:-300}" \
    "expected-step-${NANOCHAT_BUDGET_EXPECTED_STEP_SECONDS:-300}")
if [[ $convert_config_sha != none ]]; then
    settings+=$'\n'"convert-config-$convert_config_sha"
fi
if [[ -f $config_file ]]; then
    [[ $(<"$config_file") == "$settings" ]] || fail 'Dataset or run settings changed. Set NANOCHAT_4060_RUN_DIR to a new directory.'
else
    printf '%s\n' "$settings" >"$config_file.tmp"
    mv -- "$config_file.tmp" "$config_file"
fi

tokenizer_dir="$NANOCHAT_BASE_DIR/tokenizer"
if [[ -f $NANOCHAT_BASE_DIR/tokenizer.sha256 ]]; then
    stage 'Reuse the verified tokenizer'
    (cd -- "$tokenizer_dir" && sha256sum --check --status ../tokenizer.sha256) || fail 'The saved tokenizer changed or is incomplete.'
else
    stage 'Train the LCCC tokenizer'
    "$python" -m scripts.tok_train --dataset-path "$parquet_dir" --max-chars=2000000 --vocab-size=8192
    (cd -- "$tokenizer_dir" && sha256sum tokenizer.pkl token_bytes.pt) >"$NANOCHAT_BASE_DIR/tokenizer.sha256.tmp"
    mv -- "$NANOCHAT_BASE_DIR/tokenizer.sha256.tmp" "$NANOCHAT_BASE_DIR/tokenizer.sha256"
fi
if [[ ! -f $NANOCHAT_BASE_DIR/tokenizer-eval.done ]]; then
    stage 'Evaluate the tokenizer'
    "$python" -m scripts.tok_eval --dataset-path "$parquet_dir"
    touch -- "$NANOCHAT_BASE_DIR/tokenizer-eval.done"
fi

settings_sha=$(sha256sum "$config_file" | cut -d' ' -f1)
tokenizer_sha=$("$python" -c 'from nanochat.tokenizer import get_tokenizer; from nanochat.checkpoint_manager import tokenizer_sha256; print(tokenizer_sha256(get_tokenizer()))')
run_id=$("$python" -m scripts.campaign init --run-dir "$NANOCHAT_BASE_DIR" \
    --mode="${NANOCHAT_4060_MODE:-auto}" --model-tag="$model_tag" \
    --base-steps="$base_steps" --sft-steps="$sft_steps" \
    --settings-sha256="$settings_sha" --dataset-sha256="$dataset_hash" \
    --tokenizer-sha256="$tokenizer_sha" --source-sha256="$source_sha" \
    "${quality_policy_args[@]}" "${campaign_budget_args[@]}")
export NANOCHAT_RUN_ID=$run_id NANOCHAT_DATASET_SHA256=$dataset_hash
stage "Campaign run_id $run_id in $NANOCHAT_BASE_DIR"

gpu_args=(--device-type=cuda --attention-backend=fa2-torch --model-tag="$model_tag")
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
                --depth=2 --head-dim=64 --attention=mha --window-pattern=L --max-seq-len="$context" \
                --device-batch-size=1 --total-batch-size="$context" --num-iterations="$base_steps" \
                --warmup-steps=2 --timing-warmup-steps=2 --eval-every=10 --eval-tokens="$eval_tokens" \
                --core-metric-every=-1 --sample-every=-1 --save-every=5 --save-every-seconds=900 \
                --run="${WANDB_RUN:-dummy}"
            ;;
        base_eval)
            stage "Evaluate BASE step $action_step on train, validation, and test"
            base_eval_args=("${gpu_args[@]}" --step="$action_step" --dataset-path "$parquet_dir" \
                --device-batch-size=1 --split-tokens="$eval_tokens" --eval=bpb --bpb-breakdown)
            "$python" -m scripts.campaign charge --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=base_eval --gpus=1 -- "$python" -m scripts.base_eval "${base_eval_args[@]}"
            "$python" -m scripts.campaign charge --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=base_eval --gpus=1 -- "$python" -m scripts.base_eval "${base_eval_args[@]}" --split=test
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
                --stage=sft --gpus=1 -- "$python" -m scripts.chat_sft \
                "${gpu_args[@]}" "${sft_source[@]}" --sft-dataset-path "$parquet_dir" \
                --max-seq-len="$context" --device-batch-size=1 --total-batch-size="$context" \
                --num-iterations="$sft_steps" --eval-tokens="$eval_tokens" --sft-test-tokens="$eval_tokens" \
                --chatcore-every=-1 --save-every=2 --save-every-seconds=900 --run="${WANDB_RUN:-dummy}"
            ;;
        sft_eval)
            report="$NANOCHAT_BASE_DIR/eval/sft_dev_step${action_step}.json"
            stage "Run diagnostic Chinese development suite on SFT step $action_step"
            "$python" -m scripts.campaign charge --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=sft_eval --gpus=1 -- "$python" -m scripts.fixed_eval \
                "${gpu_args[@]}" --source=sft --step="$action_step" \
                --suite="$suite" --suite-sha256="$suite_sha" --train-dataset-dir="$parquet_dir" \
                "${split_audit_args[@]}" \
                --max-new-tokens=64 --tools=off --output="$report" --overwrite
            "$python" -m scripts.campaign record-eval --run-dir "$NANOCHAT_BASE_DIR" \
                --stage=sft_eval --report="$report"
            ;;
        accept)
            stage 'Verify checkpoint restoration and publish campaign acceptance'
            "$python" -m scripts.campaign accept --run-dir "$NANOCHAT_BASE_DIR"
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

if [[ ${PUBLIC_EVAL:-0} == 1 ]]; then
    stage 'Run optional public BASE and chat benchmarks'
    "$python" -m scripts.base_eval "${gpu_args[@]}" --step="$base_steps" --eval=core,sample \
        --dataset-path="$parquet_dir" --device-batch-size=1 --split-tokens="$eval_tokens"
    "$python" -m scripts.chat_eval "${gpu_args[@]}" --source=sft --batch-size=1
fi

stage "Run inference from final SFT"
"$python" -m scripts.chat_cli "${gpu_args[@]}" --source=sft --prompt="$inference_prompt"
stage "4060 workflow complete. Logs and checkpoints: $NANOCHAT_BASE_DIR"

