#!/usr/bin/env bash
# Run the gated Wikipedia BASE acceptance with the caller's existing Python.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo 'usage: reproduce_run5_wiki_acceptance.sh WORK {data|tokenizer|cache|short|resume|base|eval|retrieval|long-resource|through-base}' >&2
  exit 2
fi
work=$(realpath -m "$1")
stage=$2
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
py=${NANOCHAT_RUN5_PYTHON:-python}
mkdir -p "$work"/{source,reports,derived,tests,base,inference}
cd "$repo"
export PYTHONPATH="$repo"
export NANOCHAT_OFFLINE=1
dataset="$work/derived/wikipedia_zh"
tokenizer="$work/tokenizer"
reports="$work/reports"
model_tag=wiki-base-1000-run5
dataset_config="$repo/configs/data/wikipedia_zh.yaml"
data_cli=(--config "$dataset_config" --dataset-path "$work/source")
tokenizer_cli=(--dataset-path "$dataset" --vocab-size 16384 --mode bpe
  --max-chars 50000000 --doc-cap 10000 --seed 42 --output-dir "$tokenizer")

passed() {
  printf '%s\n' PASS > "$reports/$1.status"
}

require_pass() {
  if [[ ! -f "$reports/$1.status" || $(cat "$reports/$1.status") != PASS ]]; then
    echo "Run 5 prerequisite has not passed: $1" >&2
    exit 1
  fi
}

data() {
  if [[ ! -s "$work/source/source_manifest.json" ]]; then
    "$py" -m scripts.prepare_run5_wiki --source-dir "$work/source" \
      --raw "$work/source/raw/wikipedia-cn-20230720-filtered.jsonl" > "$reports/source-adapter.json"
  fi
  "$py" -m data.cli inspect "${data_cli[@]}" --sample-size 1 > "$reports/data_inspect.json"
  "$py" -m data.cli validate "${data_cli[@]}" > "$reports/data_validate.json"
  "$py" -m data.cli convert "${data_cli[@]}" --output-dir "$work/derived" --workers 4 \
    --reuse-existing > "$reports/data_conversion.json"
  "$py" -m data.cli verify --dataset-dir "$dataset" --reject-cross-split > "$reports/data_verify.json"
  "$py" -m data.cli convert "${data_cli[@]}" --output-dir "$work/derived-repeat" --workers 1 \
    --reuse-existing > "$reports/data_conversion_repeat.json"
  "$py" - "$dataset" "$work/derived-repeat/wikipedia_zh" "$reports" <<'PY'
import json
from pathlib import Path
import sys

from data.parquet.quality import sha256_file

def fingerprint(root):
    doc = json.loads((root / "manifest.json").read_text())
    return {split: {name: sha256_file(root / name) for name in spec["shards"]}
            for split, spec in doc["splits"].items() if spec["rows"] > 0}

primary, repeat, reports = map(Path, sys.argv[1:])
first = fingerprint(primary)
if set(first) != {"train", "val", "test"} or first != fingerprint(repeat):
    raise ValueError("Repeated conversion differs or a split is empty")
(reports / "data_reproducibility.json").write_text(json.dumps(first, indent=2) + "\n")
PY
  # Limits are resource ceilings. Reaching one fails this stage without certifying the split.
  if [[ ! -s "$dataset/near_duplicate_report.json" ]]; then
    "$py" -m data.cli near-duplicates --dataset-dir "$dataset" --full-scan \
      --max-docs 300000 --max-pairs 10000 --max-chars 2000000 \
      --max-index-postings 22000000 --max-index-shingles 42000000 \
      --max-candidate-comparisons 250000000 > "$reports/data_duplicates.json"
  fi
  local review=()
  if [[ -n ${NANOCHAT_RUN5_NEAR_REVIEW:-} ]]; then
    review=(--review-file "$NANOCHAT_RUN5_NEAR_REVIEW")
  fi
  "$py" -m data.cli split-audit --dataset-dir "$dataset" "${review[@]}" \
    --output "$reports/data_split_audit.json"
  passed data
}

train_tokenizer() {
  require_pass data
  if [[ ! -s "$tokenizer/tokenizer.json" ]]; then
    "$py" -m scripts.tok_train "${tokenizer_cli[@]}" --retrain > "$reports/tokenizer-train.log"
  fi
  "$py" -m scripts.tok_train "${tokenizer_cli[@]}" --verify-sampled-stream > "$reports/tokenizer-replay.log"
  "$py" -m scripts.audit_run5_tokenizer --dataset "$dataset" --tokenizer "$tokenizer" \
    --output "$reports/tokenizer-quality.json"
  passed tokenizer
}

cache() {
  require_pass tokenizer
  "$py" - "$dataset" "$reports/cache-isolation.json" <<'PY'
import json
from pathlib import Path
import sys
from nanochat.dataset_isolation import audit_split_isolation
Path(sys.argv[2]).write_text(json.dumps(audit_split_isolation(Path(sys.argv[1])), indent=2) + "\n")
PY
  local probe
  probe=$(mktemp -d "$work/cache-probe.XXXXXX")
  for mode in off miss hit resume; do
    "$py" -m scripts.accept_lccc_base_cache --mode "$mode" --dataset-path "$dataset" \
      --tokenizer-dir "$tokenizer" --isolation-report "$reports/cache-isolation.json" \
      --cache-dir "$probe/cache" --resume-state "$probe/resume.pt" \
      --batches 5 --output "$probe/$mode.json"
  done
  "$py" - "$probe" "$reports/cache_comparison.json" <<'PY'
import json
from pathlib import Path
import sys

root, output = map(Path, sys.argv[1:])
runs = {mode: json.loads((root / f"{mode}.json").read_text())
        for mode in ("off", "miss", "hit", "resume")}
digests = {mode: [row["sha256"] for row in run["batches"]] for mode, run in runs.items()}
if not (digests["off"] == digests["miss"] == digests["hit"] and digests["resume"] == digests["off"][3:5]):
    raise ValueError("Cold, hot or resumed packing changed the input, target or document order")
output.write_text(json.dumps({"bitwise_equal": True, "reports": str(root), "batch_sha256": digests}, indent=2) + "\n")
PY
  "$py" -m pytest -q tests/test_document_boundaries.py tests/test_dataloader_resume.py \
    > "$work/tests/cache.log"
  passed cache
}

base_train() {
  local tag=$1 steps=$2 mode=$3
  local warmup=40 save=250 val=100
  if [[ $mode == short ]]; then
    warmup=0; save=0; val=-1
  fi
  local tokenizer_sha
  tokenizer_sha=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["tokenizer_sha256"])' \
    "$reports/tokenizer-quality.json")
  NANOCHAT_BASE_DIR="$work/base" "$py" -m scripts.base_train \
    --dataset-path "$dataset" --tokenizer-dir "$tokenizer" --tokenizer-sha256 "$tokenizer_sha" \
    --device-type=cuda --training-mode=single --compute-dtype=bfloat16 --fp32-matmul-mode=strict \
    --attention-backend=sdpa --attention=mha --depth=8 --aspect-ratio=64 --head-dim=64 \
    --ffn-hidden-dim=1472 --ffn-align=64 --ffn-activation=swiglu --text-profile=plain \
    --max-seq-len=1024 --device-batch-size=4 --total-batch-size=4096 --num-iterations="$steps" \
    --packing-policy=obfd --independent-documents --track-packed-refs --reject-cross-split-duplicates \
    --tokenized-cache-dir "$work/cache" --exposure-audit-dir "$work/exposure/$tag" \
    --model-tag="$tag" --model-seed=42 --data-shuffle-seed=42 --warmup-steps="$warmup" \
    --warmdown-ratio=.65 --final-lr-frac=.05 --eval-every="$val" --eval-tokens=16384 \
    --save-every="$save" --save-every-seconds=0 --core-metric-every=-1 --sample-every=-1 \
    --cuda-graph=off --compile-projection=off --compile-rmsnorm=off --tune-gemm=off \
    --grouped-gemm=off --moe-fusion=off --fused-ce=off > "$reports/$tag.log" 2>&1
}

short() {
  require_pass cache
  for steps in 1 4 20; do
    base_train "wiki-smoke-$steps" "$steps" short
  done
  "$py" -m scripts.accept_lccc_overfit --dataset-path "$dataset" \
    --tokenizer-dir "$tokenizer" --isolation-report "$reports/cache-isolation.json" \
    --steps 50 --output "$reports/overfit.json"
  passed short
}

resume() {
  require_pass short
  "$py" -m scripts.accept_lccc_resume_43m --dataset-path "$dataset" --tokenizer-dir "$tokenizer" \
    --work "$work/resume43" --steps 100 --interrupt-step 50 --device cuda \
    --compute-dtype bfloat16 --compat off > "$reports/resume43.log" 2>&1
  passed resume
}

base() {
  require_pass resume
  base_train "$model_tag" 1000 full
  passed base
}

evaluate() {
  require_pass base
  for split in val test; do
    "$py" -m scripts.eval_base_split --checkpoint-root "$work/base/base_checkpoints" \
      --model-tag "$model_tag" --step 1000 --require-final --dataset-path "$dataset" \
      --split "$split" --device cuda --attention-backend sdpa --batch-size 4 \
      --output "$reports/${split}_metrics.json"
  done
  "$py" -m scripts.generate_lccc_base_samples --checkpoint-root "$work/base/base_checkpoints" \
    --model-tag "$model_tag" --step 1000 --output "$work/inference/samples.jsonl"
  passed eval
}

retrieval() {
  require_pass tokenizer
  local backgrounds="$work/retrieval-backgrounds"
  local trial="$work/retrieval-train"
  local updates=${NANOCHAT_RUN5_RETRIEVAL_STEPS:-512}
  mkdir -p "$work/retrieval-eval"
  if [[ ! -s "$backgrounds/backgrounds.json" ]]; then
    "$py" -m scripts.prepare_run5_retrieval --dataset "$dataset" --tokenizer "$tokenizer" --output "$backgrounds"
  fi
  "$py" -m scripts.train_retrieval_curriculum --tokenizer-dir "$tokenizer" --device cuda --compute-dtype bfloat16 \
    --background-parquet "$backgrounds/train.parquet" --dev-background-parquet "$backgrounds/dev.parquet" \
    --work "$trial" --steps "$updates" --batch-size 24 --pool-size 96 > "$reports/retrieval-train.log" 2>&1
  passed retrieval-train
  local checkpoint_id
  checkpoint_id=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_id"])' "$trial/result.json")
  "$py" -m scripts.bench_data_context 128 --device cuda --compute-dtype bfloat16 \
    --checkpoint-dir "$trial/checkpoint" --checkpoint-step "$updates" --checkpoint-id "$checkpoint_id" \
    --background-parquet "$backgrounds/fixed.parquet" --held-out-parquet "$backgrounds/held.parquet" \
    --test-background-parquet "$backgrounds/test.parquet" --samples 30 --min-accuracy .9 \
    > "$work/retrieval-eval/128.jsonl" 2> "$reports/retrieval-eval.log"
  passed retrieval-128
}

long_resource() {
  local input=${NANOCHAT_RUN5_LONG_DATA:?Set the validated long-document resource fixture directory}
  local length steps
  for length in ${NANOCHAT_RUN5_RESOURCE_LENGTHS:-8192 32768 131072 524288 1048576}; do
    steps=2
    if [[ $length == 1048576 ]]; then steps=3; fi
    local result="$work/long-probe/$length"
    if [[ -s "$result/result.json" ]]; then
      "$py" -m scripts.accept_real_long_context --data "$input" --work "$result" --length "$length" \
        --steps "$steps" --compare-resume --device cuda --compute-dtype bfloat16 --verify-existing
    else
      "$py" -m scripts.accept_real_long_context --data "$input" --work "$result" --length "$length" \
        --steps "$steps" --compare-resume --device cuda --compute-dtype bfloat16
    fi
  done
  passed long-resource
}

case "$stage" in
  data) data ;;
  tokenizer) train_tokenizer ;;
  cache) cache ;;
  short) short ;;
  resume) resume ;;
  base) base ;;
  eval) evaluate ;;
  retrieval) retrieval ;;
  long-resource) long_resource ;;
  through-base) data; train_tokenizer; cache; short; resume; base; evaluate ;;
  *) echo "Unknown Run 5 stage: $stage" >&2; exit 2 ;;
esac
