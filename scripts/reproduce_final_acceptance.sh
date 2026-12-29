#!/usr/bin/env bash
# Run selected single-GPU acceptance stages in a new directory. Historical runs are read-only.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=python
dataset=
tokenizer=
work=
plan=
long_parquet=
stages=()
continue_on_failure=0
verify_existing=0
while (($#)); do
  case "$1" in
    --python) python_bin=$2; shift 2 ;;
    --dataset) dataset=$2; shift 2 ;;
    --tokenizer) tokenizer=$2; shift 2 ;;
    --work) work=$2; shift 2 ;;
    --plan) plan=$2; shift 2 ;;
    --long-parquet) long_parquet=$2; shift 2 ;;
    --stage) stages+=("$2"); shift 2 ;;
    --continue-on-failure) continue_on_failure=1; shift ;;
    --verify-existing) verify_existing=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z $work || ${#stages[@]} -eq 0 ]]; then
  echo 'usage: reproduce_final_acceptance.sh --work NEW_DIR --dataset ACCEPTED_LCCC --tokenizer SNAPSHOT_DIR --python PYTHON --plan FROZEN_JSON --stage STAGE [--stage STAGE...] [--continue-on-failure] [--verify-existing]' >&2
  exit 2
fi
work=$(realpath -m "$work")
if [[ $work == / || $work == /hy-tmp/lccc-run1 || $work == /hy-tmp/lccc-run2 ]]; then
  echo "Refusing historical or root output: $work" >&2; exit 2
fi
mkdir -p "$work"
cd "$repo"
unset PYTHONPATH
export NANOCHAT_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0

need_inputs() {
  [[ -d $dataset && -f $tokenizer/tokenizer.json ]] || {
    echo 'Existing accepted dataset and tokenizer directory are required' >&2; return 2;
  }
}

run_new() {
  local output=$1; shift
  [[ ! -e $output ]] || { echo "Refusing to overwrite $output" >&2; return 2; }
  "$@"
}

verify_base() {
  "$python_bin" - "$work" <<'PY'
import json,math,sys
from pathlib import Path
root=Path(sys.argv[1])/'base_checkpoints/lccc-base-1000-obfd-run3'
paths=list(root.glob('run_records/*/*/events.jsonl'))
assert len(paths)==1, paths
rows=[json.loads(line) for line in paths[0].read_text().splitlines() if '"event": "update"' in line]
assert [r['step'] for r in rows]==list(range(1,1001))
assert all(math.isfinite(r['loss_per_target']) and r['valid_targets']>0 for r in rows)
assert rows[-1]['lr_multiplier']==.05
meta=json.loads((root/'meta_001000.json').read_text())
state=meta['dataloader']['states'][0]
assert state['config']['packing_algorithm']=='obfd_window_v1' and state['version']==3
print(json.dumps({'updates':len(rows),'final_lr_multiplier':rows[-1]['lr_multiplier'],
                  'packing':state['config']['packing_algorithm'],'loader_version':state['version']}))
PY
}

stage_run() {
  local stage=$1
  case "$stage" in
    environment)
      if ((verify_existing)); then [[ -s $work/environment.json ]]; return; fi
      [[ ! -e $work/environment.json ]] || return 2
      "$python_bin" -c \
        'import json,torch,sys; assert torch.__version__.startswith("2.9.1") and torch.cuda.is_available() and torch.cuda.is_bf16_supported(); x=torch.ones(4,device="cuda",dtype=torch.bfloat16); print(json.dumps({"python":sys.version,"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(),"bf16_sum":float(x.sum())}))' \
        > "$work/environment.json"
      ;;
    collect)
      if ((verify_existing)); then [[ -s $work/collect.log && $(cat "$work/collect.exit") == 0 ]]; return; fi
      [[ ! -e $work/collect.log ]] || return 2
      "$python_bin" -m pytest --collect-only -q > "$work/collect.log" 2>&1
      ;;
    data)
      need_inputs
      if ((verify_existing)); then [[ -s $work/dataset_audit.json ]]; return; fi
      run_new "$work/dataset_audit.json" "$python_bin" -m scripts.audit_lccc_derived \
        --dataset-path "$dataset" --output "$work/dataset_audit.json"
      ;;
    base)
      need_inputs
      if ((verify_existing)); then verify_base; return; fi
      [[ -n $plan && -f $plan && ! -e $work/tokenizer && ! -e $work/base_checkpoints ]] || {
        echo 'BASE requires a frozen plan and a new output directory' >&2; return 2;
      }
      cp -a "$tokenizer" "$work/tokenizer"
      cp "$plan" "$work/acceptance_plan.json"
      mkdir -p "$work/06_base_training"
      export NANOCHAT_BASE_DIR="$work"
      "$python_bin" -m scripts.base_train \
        --dataset-path "$dataset" --device-type=cuda --training-mode=single \
        --compute-dtype=bfloat16 --attention-backend=sdpa \
        --depth=8 --aspect-ratio=64 --head-dim=64 --attention=mha \
        --text-profile=plain --max-seq-len=1024 --ffn-align=64 \
        --device-batch-size=4 --total-batch-size=4096 --num-iterations=1000 \
        --independent-documents --packing-policy=obfd --track-packed-refs \
        --reject-cross-split-duplicates --tokenized-cache-dir "$work/token_cache" \
        --exposure-audit-dir "$work/exposure" --model-tag=lccc-base-1000-obfd-run3 \
        --model-seed=42 --data-shuffle-seed=42 --warmup-steps=40 \
        --warmdown-ratio=.65 --final-lr-frac=.05 --eval-every=100 \
        --eval-tokens=16384 --core-metric-every=-1 --sample-every=-1 \
        --save-every=250 --cuda-graph=off --compile-projection=off \
        --compile-rmsnorm=off --tune-gemm=off --grouped-gemm=off \
        --moe-fusion=off --fused-ce=off > "$work/06_base_training/training.log" 2>&1
      verify_base
      ;;
    evaluate)
      need_inputs
      mkdir -p "$work/08_evaluation"
      for split in val test; do
        local result="$work/08_evaluation/${split}_metrics.json"
        if ((verify_existing)); then
          "$python_bin" -c 'import json,math,sys; x=json.load(open(sys.argv[1])); assert math.isfinite(x["bpb"]) and x["valid_targets"]>0' "$result"
        else
          run_new "$result" "$python_bin" -m scripts.eval_base_split \
            --checkpoint-root "$work/base_checkpoints" --model-tag lccc-base-1000-obfd-run3 \
            --step 1000 --dataset-path "$dataset" --split "$split" --device cuda \
            --attention-backend sdpa --batch-size 4 --output "$result"
        fi
      done
      ;;
    resume43)
      need_inputs
      if ((verify_existing)); then
        "$python_bin" -m scripts.accept_lccc_resume_43m --dataset-path "$dataset" \
          --tokenizer-dir "$tokenizer" --work "$work/07_checkpoint_resume/trajectory" --compare-only
      else
        mkdir -p "$work/07_checkpoint_resume"
        [[ ! -e $work/07_checkpoint_resume/trajectory ]] || return 2
        "$python_bin" -m scripts.accept_lccc_resume_43m --dataset-path "$dataset" \
          --tokenizer-dir "$tokenizer" --work "$work/07_checkpoint_resume/trajectory"
      fi
      ;;
    numerics)
      if ((verify_existing)); then [[ -s $work/bf16_reference.json ]]; return; fi
      [[ ! -e $work/bf16_reference.json ]] || return 2
      "$python_bin" -m scripts.bench_bf16_gradient_reference > "$work/bf16_reference.json"
      ;;
    long)
      [[ -f $long_parquet ]] || { echo 'long requires --long-parquet' >&2; return 2; }
      if ((verify_existing)); then [[ -f $work/long/checkpoint-1048576.pt ]]; return; fi
      [[ ! -e $work/long ]] || return 2
      for length in 8192 32768 131072 524288 1048576; do
        "$python_bin" -m scripts.accept_real_long_context --parquet "$long_parquet" \
          --work "$work/long" --length "$length" --steps 1
      done
      "$python_bin" -m scripts.accept_real_long_context --parquet "$long_parquet" \
        --work "$work/long" --length 1048576 --steps 2 --resume
      ;;
    retrieval)
      if ((verify_existing)); then [[ -s $work/retrieval.jsonl ]]; return; fi
      [[ -d $work/long && ! -e $work/retrieval.jsonl ]] || return 2
      "$python_bin" -m scripts.bench_data_context 128 8192 32768 131072 524288 1048576 \
        --real-work "$work/long" > "$work/retrieval.jsonl"
      "$python_bin" - "$work/retrieval.jsonl" <<'PY'
import json,sys
rows=[json.loads(line) for line in open(sys.argv[1])]
assert len(rows)==6
assert rows[-1]['fixed_hits']==3 and rows[-1]['held_out_hits']==3, rows[-1]
PY
      ;;
    regression)
      if ((verify_existing)); then [[ -s $work/regression.log && $(cat "$work/regression.exit") == 0 ]]; return; fi
      [[ ! -e $work/regression.log ]] || return 2
      "$python_bin" -m pytest -q > "$work/regression.log" 2>&1
      ;;
    *) echo "Unknown stage: $stage" >&2; return 2 ;;
  esac
}

failed=0
for stage in "${stages[@]}"; do
  if [[ $stage == all ]]; then
    echo 'Select explicit stages; the million-token and full-regression stages are resource intensive' >&2
    exit 2
  fi
  echo "[acceptance] starting $stage"
  if stage_run "$stage"; then
    printf '0\n' > "$work/$stage.exit"
  else
    rc=$?
    printf '%s\n' "$rc" > "$work/$stage.exit"
    failed=1
    if (( !continue_on_failure )); then exit "$rc"; fi
  fi
done
exit "$failed"
