#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

fail() { printf '%s\n' "$*" >&2; exit 1; }
stage() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }

source_dir=$(realpath -e -- "${LCCC_SOURCE_DIR:-/mnt/d/LLM数据集/LCCC-base-split}")
output_root=$(realpath -m -- "${PARQUET_OUTPUT_DIR:-/mnt/d/data/nanochat}")
parquet_dir="$output_root/lccc_base"
run_dir=${NANOCHAT_4060_RUN_DIR:-"$PWD/dev-ignore/4060/lccc-d2-single-digits"}
base_steps=${BASE_STEPS:-20}
sft_steps=${SFT_STEPS:-8}
[[ $base_steps =~ ^[1-9][0-9]*$ && $sft_steps =~ ^[1-9][0-9]*$ ]] || fail 'BASE_STEPS and SFT_STEPS must be positive integers.'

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
python=.venv/bin/python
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
        --dataset-path "$source_dir" --output-dir "$output_root" --workers 3 --preserve-turns \
        >"$NANOCHAT_BASE_DIR/convert.log" 2>&1 || {
            tail -n 30 "$NANOCHAT_BASE_DIR/convert.log" >&2
            fail 'LCCC conversion failed.'
        }
else
    stage "Verify existing LCCC Parquet at $parquet_dir"
fi

dataset_hash=$("$python" - "$parquet_dir" "$source_dir" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

root, source = map(Path, sys.argv[1:])
manifest_bytes = (root / "manifest.json").read_bytes()
manifest = json.loads(manifest_bytes)
if Path(manifest["source"]).resolve() != source:
    raise SystemExit(f"{root} was built from a different LCCC source.")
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
        stat = path.stat()
        signature.update(f"{path.name} {stat.st_size} {stat.st_mtime_ns}\n".encode())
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
settings=$(printf '%s\n' "$parquet_dir" "$dataset_hash" "d2/head64/context$context" \
    "tokenizer-pattern-$tokenizer_pattern_hash" \
    "tokenizer-8192/2000000" "base-$base_steps/sft-$sft_steps")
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

latest_checkpoint() {
    "$python" - "$1" "$2" <<'PY'
import json
from pathlib import Path
import re
import sys
from zipfile import is_zipfile

directory, limit = Path(sys.argv[1]), int(sys.argv[2])
steps = (path.stem.removeprefix("meta_") for path in directory.glob("meta_*.json"))
for step in sorted((int(step) for step in steps if step.isdecimal()), reverse=True):
    if step > limit:
        continue
    meta_path = directory / f"meta_{step:06d}.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read checkpoint metadata {meta_path}: {error}") from error
    if not isinstance(meta, dict):
        raise SystemExit(f"Invalid checkpoint metadata: {meta_path}")

    model_path = directory / f"model_{step:06d}.pt"
    is_bound_checkpoint = any(
        key in meta for key in ("checkpoint_format_version", "checkpoint_id", "tokenizer", "optimizer_ranks")
    )
    if is_bound_checkpoint:
        tokenizer = meta.get("tokenizer")
        digest = tokenizer.get("sha256") if isinstance(tokenizer, dict) else None
        optimizer_ranks = meta.get("optimizer_ranks")
        if (
            meta.get("step") != step
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or not isinstance(optimizer_ranks, list)
            or not all(type(rank) is int and rank >= 0 for rank in optimizer_ranks)
            or 0 not in optimizer_ranks
        ):
            raise SystemExit(f"Invalid committed checkpoint metadata: {meta_path}")
        snapshot = directory / "tokenizers" / f"{digest}.json"
        if not snapshot.is_file():
            raise SystemExit(f"Missing tokenizer snapshot for {meta_path}: {snapshot}")
    else:
        optimizer_ranks = [0]

    optimizer_paths = (
        directory / f"optim_{step:06d}_rank{rank}.pt" for rank in optimizer_ranks
    )
    if meta.get("step") != step or not (is_zipfile(model_path) and all(map(is_zipfile, optimizer_paths))):
        if is_bound_checkpoint:
            raise SystemExit(f"Missing or unreadable files for committed checkpoint: {meta_path}")
        continue
    dataloader = meta.get("dataloader")
    if not is_bound_checkpoint and not (isinstance(dataloader, dict) and "tokenizer_sha256" in dataloader):
        print(step, "unverified")
    else:
        print(step)
    break
PY
}

gpu_args=(--device-type=cuda --attention-backend=fa2-torch --model-tag="$model_tag")
base_checkpoint=$(latest_checkpoint "$base_checkpoint_dir" "$base_steps")
sft_checkpoint=$(latest_checkpoint "$sft_checkpoint_dir" "$sft_steps")
read -r base_step base_tokenizer_status <<<"$base_checkpoint"
read -r sft_step sft_tokenizer_status <<<"$sft_checkpoint"
if [[ $base_step == "$base_steps" ]]; then
    stage "Reuse the BASE checkpoint at step $base_step"
else
    [[ $sft_step != "$sft_steps" ]] || fail 'The completed SFT checkpoint is missing its matching BASE checkpoint.'
    resume=()
    if [[ -n $base_step ]]; then
        resume=(--resume-from-step="$base_step")
        stage "Resume BASE from step $base_step to step $base_steps"
    else
        stage "Train the 2-layer BASE model for $base_steps steps"
    fi
    "$python" -m scripts.base_train "${gpu_args[@]}" "${resume[@]}" --dataset-path "$parquet_dir" \
        --depth=2 --head-dim=64 --attention=mha --window-pattern=L --max-seq-len="$context" \
        --device-batch-size=1 --total-batch-size="$context" --num-iterations="$base_steps" \
        --warmup-steps=2 --timing-warmup-steps=2 --eval-every=10 --eval-tokens="$eval_tokens" \
        --core-metric-every=-1 --sample-every=-1 --save-every=5 --run="${WANDB_RUN:-dummy}"
    base_checkpoint=$(latest_checkpoint "$base_checkpoint_dir" "$base_steps")
    read -r base_step base_tokenizer_status <<<"$base_checkpoint"
    [[ $base_step == "$base_steps" ]] || fail 'BASE final checkpoint is incomplete.'
fi

stage 'Evaluate BASE BPB on train, validation, and test'
base_eval_args=("${gpu_args[@]}" --step="$base_steps" --dataset-path "$parquet_dir"
    --device-batch-size=1 --split-tokens="$eval_tokens")
if [[ $base_tokenizer_status == unverified ]]; then
    [[ ${NANOCHAT_ALLOW_UNVERIFIED_TOKENIZER:-0} == 1 ]] || fail 'The legacy BASE checkpoint has no tokenizer fingerprint. Set NANOCHAT_ALLOW_UNVERIFIED_TOKENIZER=1 to evaluate it with the original tokenizer.'
    base_eval_args+=(--allow-unverified-tokenizer)
fi
"$python" -m scripts.base_eval "${base_eval_args[@]}" --eval=bpb
"$python" -m scripts.base_eval "${base_eval_args[@]}" --eval=bpb --split=test

if [[ $sft_step == "$sft_steps" ]]; then
    stage "Reuse the SFT checkpoint at step $sft_steps"
else
    stage "Fine-tune the BASE checkpoint on local LCCC for $sft_steps steps"
    "$python" -m scripts.chat_sft "${gpu_args[@]}" --model-step="$base_steps" --sft-dataset-path "$parquet_dir" \
        --max-seq-len="$context" --device-batch-size=1 --total-batch-size="$context" --num-iterations="$sft_steps" \
        --eval-tokens="$eval_tokens" --sft-test-tokens="$eval_tokens" --chatcore-every=-1 --run="${WANDB_RUN:-dummy}"
    sft_checkpoint=$(latest_checkpoint "$sft_checkpoint_dir" "$sft_steps")
    read -r sft_step sft_tokenizer_status <<<"$sft_checkpoint"
    [[ $sft_step == "$sft_steps" ]] || fail 'SFT final checkpoint is incomplete.'
fi

sft_eval_args=("${gpu_args[@]}" --source=sft --step="$sft_steps")
if [[ $sft_tokenizer_status == unverified ]]; then
    [[ ${NANOCHAT_ALLOW_UNVERIFIED_TOKENIZER:-0} == 1 ]] || fail 'The legacy SFT checkpoint has no tokenizer fingerprint. Set NANOCHAT_ALLOW_UNVERIFIED_TOKENIZER=1 to load it with the original tokenizer.'
    sft_eval_args+=(--allow-unverified-tokenizer)
fi

if [[ ${PUBLIC_EVAL:-0} == 1 ]]; then
    stage 'Run the public BASE and chat benchmarks'
    "$python" -m scripts.base_eval "${base_eval_args[@]}" --eval=core,sample
    "$python" -m scripts.chat_eval "${sft_eval_args[@]}" --batch-size=1
fi

stage "Run inference from SFT step $sft_steps"
"$python" -m scripts.chat_cli "${sft_eval_args[@]}" --prompt="$inference_prompt"
stage "4060 workflow complete. Logs and checkpoints: $NANOCHAT_BASE_DIR"
