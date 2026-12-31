#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

phase=${1:?Supply a phase or all}
work=${2:?Supply a work directory}
archive=${3:-}
py=${NANOCHAT_PYTHON:-python}
mkdir -p "$work/logs"
work=$(realpath "$work")
logs="$work/logs"
audit="$work/admission/split_isolation_report.json"
if [[ ! -e "$work/.gitignore" ]]; then
    printf '%s\n' /dataset/ /tokenizer/ /campaign/ /replay/ /rejected/ /cpt_inputs/ /token-cache/ \
        /cache-resume.json /optional-gpu/ /admission/sealed_test_keys.json > "$work/.gitignore"
fi
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1
export NANOCHAT_STRICT_REPLAY=1 TORCH_COMPILE_DISABLE=1 NANOCHAT_MEASURE_CUDA=1
export NANOCHAT_BASE_DIR="$work/campaign"
unset NANOCHAT_RUN_ID NANOCHAT_GRID_CHUNK NANOCHAT_TRIAL_RESULT

log_run() {
    local name=$1
    shift
    local status=0
    {
        printf '%q ' "$@"
        printf '\n'
        "$@"
    } > "$logs/$name.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$logs/$name.exit"
    return "$status"
}

prepare() {
    [[ -n "$archive" ]] || { printf '%s\n' 'Supply the path of the pinned LCCC archive.' >&2; return 1; }
    log_run prepare "$py" -m scripts.prepare_lccc_isolation --archive "$archive" --output "$work/dataset" \
        --source-manifest "$work/source_manifest.json"
    log_run strict-audit "$py" -m nanochat.lifecycle_isolation --dataset "$work/dataset" --output "$work/admission" --casefold
    log_run minhash "$py" -m scripts.data_isolation_evidence minhash "$work"
}

tokenizer() {
    local args=(--dataset-path "$work/dataset" --data-isolation-report "$audit" --output-dir "$work/tokenizer"
                --vocab-size=4096 --max-chars=200000 --doc-cap=512 --seed=42)
    log_run tokenizer-fit "$py" -m scripts.tok_train "${args[@]}" --retrain
    log_run tokenizer-verify "$py" -m scripts.tok_train "${args[@]}" --verify-sampled-stream
}

base_args=(--device-type=cuda --attention=mha --attention-backend=sdpa --depth=4 --aspect-ratio=64
           --head-dim=64 --window-pattern=L --max-seq-len=256 --device-batch-size=2 --total-batch-size=1024
           --num-iterations=100 --compute-dtype=bfloat16 --execution-mode=eager --model-seed=42 --data-shuffle-seed=42
           --independent-documents --warmup-steps=5 --warmdown-ratio=.4 --save-every=50 --save-every-seconds=0
           --core-metric-every=-1 --sample-every=-1 --eval-every=50 --eval-final-only --eval-tokens=8192
           --model-tag=lccc --strict-data-isolation "--data-isolation-report=$audit" "--dataset-path=$work/dataset")
base() {
    log_run base "$py" -m scripts.base_train "${base_args[@]}" "--tokenizer-dir=$work/tokenizer"
}

cpt() {
    "$py" - "$work" <<'PY'
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import pyarrow.parquet as pq
from data.parquet.quality import sha256_file

root = Path(sys.argv[1])
output = root / "cpt_inputs"
output.mkdir(exist_ok=True)
fields = ("text", "source_document_id", "dataset_id", "dataset_revision", "source_id", "sample_id", "group_id")
for split in ("train", "val"):
    target = output / f"{split}.jsonl"
    with NamedTemporaryFile("w", dir=output, encoding="utf-8", delete=False) as stream:
        staged = Path(stream.name)
        try:
            with pq.ParquetFile(root / "dataset" / split / "part-00000.parquet") as parquet:
                for batch in parquet.iter_batches(columns=list(fields)):
                    for row in batch.to_pylist():
                        print(json.dumps(dict(row, split=split), ensure_ascii=False), file=stream)
            stream.close()
            if target.exists():
                if sha256_file(staged) != sha256_file(target):
                    raise ValueError(f"Frozen CPT input differs at {target}")
            else:
                staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
PY
    log_run cpt-bf16 "$py" -m scripts.cpt_train --source-dir "$work/campaign/base_checkpoints/lccc" --source-step=100 \
        --output-dir "$work/campaign/cpt_checkpoints/lccc-cpt-verified" --train "$work/cpt_inputs/train.jsonl" \
        --validation "$work/cpt_inputs/val.jsonl" --steps=20 --accumulation-steps=2 --max-seq-len=256 --device=cuda \
        --compute-dtype=bfloat16 --execution-mode=eager --attention-backend=sdpa --strict-data-isolation --data-guard=reject
}

sft() {
    log_run sft-bf16 "$py" -m scripts.chat_sft --init-source=cpt --init-model-tag=lccc-cpt-verified \
        --model-tag=lccc-sft-verified --model-step=20 --device-type=cuda --compute-dtype=bfloat16 --attention-backend=sdpa \
        --execution-mode=eager --max-seq-len=256 --device-batch-size=2 --total-batch-size=1024 --num-iterations=30 \
        --warmup-steps=3 --load-optimizer=0 --eval-every=10 --eval-tokens=8192 --chatcore-every=-1 \
        --min-val-examples=8 --min-val-targets=64 --min-val-task-examples=1 --sft-test-tokens=0 --save-every=15 \
        --strict-data-isolation "--sft-dataset-path=$work/dataset" "--data-isolation-report=$audit"
}

replay() {
    NANOCHAT_BASE_DIR="$work/replay" NANOCHAT_GRID_CHUNK=50 NANOCHAT_TRIAL_RESULT="$work/replay-trial.json" \
        log_run base-prefix "$py" -m scripts.base_train "${base_args[@]}" "--tokenizer-dir=$work/tokenizer"
    NANOCHAT_BASE_DIR="$work/replay" log_run base-resume "$py" -m scripts.base_train "${base_args[@]}" --resume-from-step=50
    log_run resume-compare "$py" -m scripts.data_isolation_evidence resume "$work"
}

cache() {
    "$py" - "$work" <<'PY'
import json
from pathlib import Path
import sys

from nanochat.dataset_isolation import audit_split_isolation

root = Path(sys.argv[1])
report = audit_split_isolation(root / "dataset", casefold=True)
if not report["passed"]:
    raise ValueError(report["error"])
(root / "cache_inventory.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
    for mode in off miss hit resume; do
        log_run "cache-$mode" "$py" -m scripts.accept_lccc_base_cache --mode "$mode" \
            --dataset-path "$work/dataset" --tokenizer-dir "$work/tokenizer" --isolation-report "$work/cache_inventory.json" \
            --cache-dir "$work/token-cache" --resume-state "$work/cache-resume.json" --batches=5 \
            --output "$work/cache-$mode.jsonl"
    done
    log_run cache-compare "$py" -m scripts.data_isolation_evidence cache "$work"
}

sealed_test() (
    flock --exclusive 9
    if [[ -e "$work/sealed_test.json" ]]; then
        return
    fi
    log_run freeze "$py" -m scripts.data_isolation_evidence freeze "$work"
    local checkpoint
    checkpoint=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_id"])' "$work/frozen_checkpoint.json")
    log_run sealed-test "$py" -m scripts.eval_base_split --checkpoint-root "$work/campaign/base_checkpoints" \
        --model-tag=lccc --step=100 --checkpoint-id="$checkpoint" --require-final --dataset-path "$work/dataset" \
        --split=test --batch-size=2 --device=cuda --output "$work/sealed_test.json"
) 9>"$work/.sealed_test.lock"

negative() {
    local status=0 contaminated="$work/rejected/contaminated-cpt.jsonl"
    NANOCHAT_BASE_DIR="$work/rejected" log_run strict-negative "$py" -m scripts.base_train \
        "${base_args[@]}" "--tokenizer-dir=$work/tokenizer" --no-reject-cross-split-duplicates || status=$?
    if [[ "$status" -eq 0 ]] || ! grep -Fq "Strict BASE data isolation requires" "$logs/strict-negative.log" ||
        find "$work/rejected" -name 'model_*.pt' -print -quit 2>/dev/null | grep -q .; then
        printf '%s\n' 1 > "$logs/strict-negative.exit"
        return 1
    fi
    printf '%s\n' "$status" > "$logs/strict-negative-process.exit"
    mkdir -p "$work/rejected"
    "$py" - "$work/cpt_inputs/val.jsonl" "$contaminated" <<'PY'
import json
from pathlib import Path
import sys

with Path(sys.argv[1]).open(encoding="utf-8") as stream:
    row = json.loads(stream.readline())
row["split"] = "train"
Path(sys.argv[2]).write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
PY
    status=0
    log_run cpt-negative "$py" -m scripts.cpt_train --source-dir "$work/campaign/base_checkpoints/lccc" \
        --source-step=100 --output-dir "$work/rejected/cpt" --train "$contaminated" \
        --validation "$work/cpt_inputs/val.jsonl" --steps=1 --max-seq-len=256 --device=cuda \
        --compute-dtype=bfloat16 --execution-mode=eager --attention-backend=sdpa --strict-data-isolation --data-guard=reject ||
        status=$?
    if [[ "$status" -eq 0 ]] || ! grep -Fiq 'validation leakage' "$logs/cpt-negative.log" ||
        find "$work/rejected" -name 'model_*.pt' -print -quit | grep -q .; then
        printf '%s\n' 1 > "$logs/strict-negative.exit"
        return 1
    fi
    printf '%s\n' "$status" > "$logs/cpt-negative-process.exit"
    printf '%s\n' 0 > "$logs/strict-negative.exit"
}

collect() {
    log_run collect "$py" -m scripts.data_isolation_evidence collect "$work"
}

regressions() {
    local scratch
    scratch=$(mktemp -d /tmp/nanochat-data-isolation-pytest.XXXXXX)
    CUDA_VISIBLE_DEVICES="" log_run regression "$py" -m pytest -q --basetemp "$scratch" --junitxml "$logs/regression.xml" \
        tests/test_data_lifecycle_isolation.py tests/test_base_split_isolation.py tests/test_document_isolation.py \
        tests/test_lccc_isolation.py tests/test_tok_train_provenance.py tests/test_training_integrity_review.py \
        data/tests/test_dialogue_overlap.py data/tests/test_quality_provenance.py data/tests/test_dialogue_reconciliation.py \
        tests/test_training_routes.py tests/test_formal_stages.py tests/test_stage_training.py \
        tests/test_dataloader_resume.py tests/test_continual.py tests/test_checkpoint_manager.py tests/test_training_cycle.py \
        tests/test_attention_backend_audit.py tests/test_indexer_observer.py
}

case "$phase" in
    prepare|tokenizer|base|cpt|sft|replay|cache|sealed_test|negative|regressions|collect) "$phase" ;;
    all) prepare; tokenizer; base; cpt; sft; replay; cache; sealed_test; negative; regressions; collect ;;
    *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
