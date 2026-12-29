#!/usr/bin/env bash
# Bounded real-data BASE -> SFT engineering check on one CUDA device.
set -euo pipefail

if [[ $# -ne 3 || -e $3 ]]; then
  echo "usage: bash runs/training_upgrade_small_single.sh ACCEPTED_LCCC TOKENIZER_DIR NEW_WORK_DIR" >&2
  exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
accepted=$(realpath "$1")
tokenizer=$(realpath "$2")
work=$3
mkdir -p "$work/base/tokenizer"
work=$(realpath "$work")
cp "$tokenizer"/* "$work/base/tokenizer/"
cd "$repo"
source "$repo/runs/training_helpers.sh"
python=$(command -v python)

if python -c 'import torch; assert torch.__version__.startswith("2.4.")' 2>/dev/null; then
  export PYTHONPATH="$repo/scripts/cloud_torch24_compat:$repo${PYTHONPATH:+:$PYTHONPATH}"
else
  export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
fi
export NANOCHAT_OFFLINE=1 NANOCHAT_BASE_DIR="$work/base"

python -m scripts.prepare_modelscope_lccc_acceptance \
  --accepted-dataset "$accepted" --tokenizer-dir "$tokenizer" \
  --output "$work/lccc-small" --train-rows 1024 --val-rows 128 --test-rows 128 \
  --modelscope-revision f10e2a940db862dd744a4f92faa4c90f58f4c567 \
  --source-archive-sha256 f5203511cd8d6a608008af0aa290aa516d983abc16aa510471e3c4ee6bca7886

python -m scripts.base_train \
  --dataset-path "$work/lccc-small" --device-type=cuda --training-mode=single \
  --compute-dtype=bfloat16 --attention-backend=sdpa --depth=2 --aspect-ratio=32 \
  --head-dim=64 --attention=mha --text-profile=plain --max-seq-len=128 \
  --ffn-align=64 --device-batch-size=1 --total-batch-size=128 --num-iterations=2 \
  --model-tag=defaults-smoke --model-seed=42 --data-shuffle-seed=42 \
  --eval-every=1 --eval-final-only --eval-tokens=4096 --core-metric-every=-1 --sample-every=-1 \
  --save-every=1 --cuda-graph=off --compile-projection=off --compile-rmsnorm=off \
  --tune-gemm=off --grouped-gemm=off --moe-fusion=off --fused-ce=off \
  > "$work/base.log" 2>&1
base_step=$(nanochat_final_step defaults-smoke base)

python -m scripts.chat_sft \
  --device-type=cuda --training-mode=single --compute-dtype=bfloat16 \
  --attention-backend=sdpa --model-step="$base_step" --init-model-tag=defaults-smoke \
  --model-tag=defaults-sft --load-optimizer=0 --sft-dataset-path="$work/lccc-small" \
  --mmlu-epochs=0 --gsm8k-epochs=0 --num-iterations=1 --max-seq-len=128 \
  --device-batch-size=1 --total-batch-size=128 --eval-every=-1 --eval-tokens=4096 \
  --min-val-examples=1 --min-val-targets=1 --min-val-task-examples=1 \
  --save-every=1 --cuda-graph=off > "$work/sft.log" 2>&1
sft_step=$(nanochat_final_step defaults-sft sft)

python -m scripts.accept_lccc_resume \
  --dataset-path "$work/lccc-small" --tokenizer-dir "$tokenizer" \
  --work "$work/resume" --device cuda --compute-dtype bfloat16 \
  > "$work/resume.log" 2>&1

python - "$work" "$base_step" "$sft_step" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
base_step, sft_step = map(int, sys.argv[2:])
base = json.loads((root / f"base/base_checkpoints/defaults-smoke/meta_{base_step:06d}.json").read_text())
sft = json.loads((root / f"base/chatsft_checkpoints/defaults-sft/meta_{sft_step:06d}.json").read_text())
resume = json.loads((root / "resume/comparison.json").read_text())
result = {
    "base_packing_algorithm": base["dataloader"]["states"][0]["config"]["packing_algorithm"],
    "sft_packing_policy": sft["sft_resume"]["config"]["sft_packing_policy"],
    "resume_bitwise_equal": resume["bitwise_equal"],
    "base_log": str(root / "base.log"), "sft_log": str(root / "sft.log"),
}
if result["base_packing_algorithm"] != "obfd_window_v1" or result["sft_packing_policy"] != "bfd" or not resume["bitwise_equal"]:
    raise SystemExit(f"Single-device training acceptance failed: {result}")
(root / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result))
PY
