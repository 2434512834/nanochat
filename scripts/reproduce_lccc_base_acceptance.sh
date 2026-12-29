#!/usr/bin/env bash
# Reproduce the recorded LCCC BASE engineering run in a new output directory.
set -euo pipefail

if [[ $# -ne 1 || -e $1 ]]; then
  echo "usage: bash scripts/reproduce_lccc_base_acceptance.sh NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
work=$1
mkdir -p "$work/source/raw" "$work/base" "$work/reports" "$work/cache"
work=$(cd "$work" && pwd)
cd "$repo"

# The cloud run used torch 2.4.0+cu121 with this opt-in API shim. The pinned
# project torch 2.9.1 does not need it. Record the actual version on replay.
if python -c 'import torch; assert torch.__version__.startswith("2.4.")' 2>/dev/null; then
  export NANOCHAT_TORCH24_COMPAT=1
  export PYTHONPATH="$repo/scripts/cloud_torch24_compat:$repo${PYTHONPATH:+:$PYTHONPATH}"
else
  export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
fi
python -c 'from scripts.cloud_torch24_compat import probe_runtime; probe_runtime()'
export NANOCHAT_OFFLINE=1
export NANOCHAT_BASE_DIR="$work/base"
export NANOCHAT_TOKENIZER_DIR="$work/base/tokenizer"

revision=f10e2a940db862dd744a4f92faa4c90f58f4c567
archive="$work/source/LCCC-base-split.zip"
raw=${LCCC_SOURCE_DIR:-"$work/source/raw"}
if [[ -z ${LCCC_SOURCE_DIR:-} ]]; then
  curl -fL --retry 3 \
    "https://www.modelscope.cn/datasets/OmniData/LCCC/resolve/$revision/raw/LCCC-base-split.zip" \
    -o "$archive"
  printf '%s  %s\n' f5203511cd8d6a608008af0aa290aa516d983abc16aa510471e3c4ee6bca7886 "$archive" | sha256sum -c -
  for split in train valid test; do
    unzip -p "$archive" "LCCC-base_${split}.json" > "$raw/LCCC-base_${split}.json"
  done
fi
printf '%s  %s\n' f3a6bb3d3f0436bfad341d118b85b8f9e3cd4d71f89445b5824b358172501ffb "$raw/LCCC-base_train.json" | sha256sum -c -
printf '%s  %s\n' 9f69063fc36067426ad9f7ac2c50769388065867ddd127e2fbc398df929637f0 "$raw/LCCC-base_valid.json" | sha256sum -c -
printf '%s  %s\n' 80e7b6aff91093c1676519e1550265ea70a10fbc9cf3a3a52277176f63b7c79b "$raw/LCCC-base_test.json" | sha256sum -c -

python -m data.cli convert --dataset-path "$raw" \
  --output-dir "$work/derived" --preserve-turns --session-isolation
dataset="$work/derived/lccc_base"
python -m data.cli verify --dataset-dir "$dataset" --reject-cross-split
python -m scripts.audit_lccc_derived --dataset-path "$dataset" \
  --output "$work/reports/accepted_quality_scan.json"

tokenizer_args=(--dataset-path "$dataset" --vocab-size 16384 --mode "${NANOCHAT_LCCC_TOKENIZER_MODE:-bpe}"
  --max-chars 50000000 --doc-cap 10000 --seed 42 --output-dir "$NANOCHAT_TOKENIZER_DIR")
python -m scripts.tok_train "${tokenizer_args[@]}" --retrain
python -m scripts.tok_train "${tokenizer_args[@]}" --verify-sampled-stream
NANOCHAT_TOKENIZER_SHA256=$(python - "$NANOCHAT_TOKENIZER_DIR" <<'PY'
import sys
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
print(tokenizer_sha256(RustBPETokenizer.from_directory(sys.argv[1])))
PY
)
export NANOCHAT_TOKENIZER_SHA256

export LCCC_ACCEPT_DATASET="$dataset"
export LCCC_ACCEPT_BASE="$work/base"
export LCCC_ACCEPT_REPORTS="$work/reports"
python - <<'PY'
import json
import os
from pathlib import Path
import pyarrow.parquet as pq
from nanochat.tokenizer import RustBPETokenizer
from scripts.bench_tokenizer_zh import PROBES, text_metrics

dataset = Path(os.environ["LCCC_ACCEPT_DATASET"])
manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
texts = []
for name in manifest["splits"]["val"]["shards"]:
    for batch in pq.ParquetFile(dataset / name).iter_batches(batch_size=1024, columns=["text"]):
        texts.extend(batch.column(0).to_pylist())
        if len(texts) >= 4000:
            break
    if len(texts) >= 4000:
        break
texts = texts[:4000]
if len(texts) != 4000:
    raise ValueError("Fewer than 4,000 accepted validation documents")
tokenizer = RustBPETokenizer.from_directory(Path(os.environ["LCCC_ACCEPT_BASE"]) / "tokenizer")
result = {"split": "val", "first_n_documents": 4000,
          "metrics": text_metrics(tokenizer, texts),
          "probes": {key: text_metrics(tokenizer, values) for key, values in PROBES.items()}}
(Path(os.environ["LCCC_ACCEPT_REPORTS"]) / "validation_compression.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

python -m scripts.base_train \
  --dataset-path "$dataset" --device-type=cuda --training-mode=single \
  --compute-dtype=bfloat16 --attention-backend=sdpa \
  --depth=8 --aspect-ratio=64 --head-dim=64 --attention=mha \
  --text-profile=plain --max-seq-len=1024 --ffn-align=64 \
  --device-batch-size=4 --total-batch-size=4096 --num-iterations=1000 \
  --packing-policy=fifo_bestfit \
  --independent-documents --track-packed-refs --reject-cross-split-duplicates \
  --tokenized-cache-dir "$work/cache" --exposure-audit-dir "$work/exposure" \
  --model-tag=lccc-base-1000-v1 --model-seed=42 --data-shuffle-seed=42 \
  --warmup-steps=40 --warmdown-ratio=.65 --eval-every=100 --eval-tokens=16384 \
  --core-metric-every=-1 --sample-every=-1 --save-every=250 \
  --cuda-graph=off --compile-projection=off --compile-rmsnorm=off \
  --tune-gemm=off --grouped-gemm=off --moe-fusion=off --fused-ce=off \
  > "$work/reports/training.log" 2>&1

checkpoint="$work/base/base_checkpoints"
for split in val test; do
  python -m scripts.eval_base_split --checkpoint-root "$checkpoint" \
    --model-tag lccc-base-1000-v1 --step 1000 --dataset-path "$dataset" \
    --split "$split" --device cuda --attention-backend sdpa \
    --batch-size 4 --output "$work/reports/${split}_metrics.json"
done
python -m scripts.generate_lccc_base_samples --checkpoint-root "$checkpoint" \
  --model-tag lccc-base-1000-v1 --step 1000 \
  --output "$work/reports/generation_samples.jsonl"

isolation=$(find "$work/base/data_quality/lccc-base-1000-v1" -name 'split-isolation-*.json' -print -quit)
test -n "$isolation"
for mode in off miss hit resume; do
  python -m scripts.accept_lccc_base_cache --mode "$mode" \
    --dataset-path "$dataset" --tokenizer-dir "$work/base/tokenizer" \
    --isolation-report "$isolation" --cache-dir "$work/cache_probe" \
    --resume-state "$work/cache_replay.pt" \
    --output "$work/reports/cache_${mode}.json"
done

python -m scripts.accept_lccc_overfit --dataset-path "$dataset" \
  --tokenizer-dir "$work/base/tokenizer" --isolation-report "$isolation" \
  --steps 50 --output "$work/reports/overfit.json"

python -m scripts.accept_lccc_resume --dataset-path "$dataset" \
  --tokenizer-dir "$work/base/tokenizer" --work "$work/resume"

python -m pytest -q tests/test_raw_to_weights.py tests/test_eval_base_split.py \
  tests/test_accept_lccc_resume.py
