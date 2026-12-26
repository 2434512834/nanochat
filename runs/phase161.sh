#!/usr/bin/env bash
# Execute from a WSL/Linux checkout with preinstalled dependencies. No downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:-single}
if [[ ${2:-} != isolated ]]; then
    exec unshare -Urn bash -c 'ip link set lo up && exec bash "$1" "$2" isolated' _ runs/phase161.sh "$target"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled UV_OFFLINE=1 NANOCHAT_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
a=${QWEN_PYTHON:-python}
f=${NATIVE_PYTHON:-python}
r=$(mktemp -d "${TMPDIR:-/tmp}/nanochat-q161.XXXXXXXX")
echo "Results $r"
mkdir "$r/logs"
exec > >(tee "$r/logs/run.log") 2>&1
g=$("$f" -c 'import torch; print(torch.cuda.get_device_name())')
case "$target:$g" in
    4060ti:*4060\ Ti*|3090:*3090*|a800:*A800*|single:*|multi:*) ;;
    *) echo "Wrong GPU $target / $g"; exit 2;;
esac
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
df -h "$r"
: "${NATIVE_SOURCE:?local GPT checkpoint directory with tokenizer required}"
step=${NATIVE_STEP:-256}
replica(){
    NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 GLOO_SOCKET_IFNAME=lo "$f" -m torch.distributed.run \
        --nnodes=1 --nproc-per-node="$2" --master-addr=127.0.0.1 --master-port=29164 \
        -m scripts.quant_rank_probe --source "$NATIVE_SOURCE" --step "$step" --device "$1" --output "$r/$1.json"
}
if [[ $target == multi ]]; then
    n=$("$f" -c 'import torch; print(torch.cuda.device_count())')
    (( n >= 2 )) || { echo "Two GPUs required"; exit 2; }
    replica cuda "$n"
    sha256sum "$r/cuda.json"
    exit
fi
m=${QWEN_MODEL:?local complete Qwen3-1.7B snapshot required}
kd=${KDCONV:?local KDConv film directory required}
sha256sum "$m"/*.safetensors "$m"/*.json "$kd"/{train,dev,test}.json >"$r/inputs.sha256"
"$a" -m scripts.qwen_corpus "$kd" "$r"
qrun(){ "$a" -m scripts.qwen_acceptance "$m" "$r" "$@"; }
for mode in bf16 fused native w8 w4 mixed e4m3 nf4 mx_fp4 smoothquant awq; do
    opts=()
    if [[ $mode == fused || $mode == bf16 ]]; then opts=(--lengths 128 512 1024 2048 4096 8192 12288); fi
    qrun "$mode" "${opts[@]}" >"$r/logs/$mode.log" 2>&1
done
for mode in fused native;do
    for group in 32 64 128;do
        qrun "$mode" --validation-only --prepare-decode --group "$group" --label "fast-$mode-$group"
        if [[ $mode == native ]];then break;fi
    done
    snapshot=("$a" -m scripts.qwen_snapshot_check "$r/export-$mode" "$r/$mode-proof.json")
    "${snapshot[@]}" --source "$m" --mode "$mode"
    "${snapshot[@]}"
done
set -e
for tag in 08 10 12;do
    qrun fused --max-error 0.$tag --label adaptive-$tag --validation-only
done
variants=(bf16 fused gemv)
for round in {1..10}; do
  for i in {0..2}; do
    name=${variants[$(((i+round-1)%3))]}
    mode=$name
    flags=()
    if [[ $name == gemv ]]; then mode=fused; flags+=(--prepare-decode); fi
    label=trial-$name-$round

    qrun "$mode" "${flags[@]}" --benchmark-only --label "$label" --warmup 100 --steps 128 >$r/logs/$label.log 2>&1 || { tail -6 "$r/logs/$label.log"; exit 1; }
    echo "$label" "$(tail -2 $r/logs/$label.log |head -1)"
  done
done
set -e
for mode in bf16 fused native;do
 for steps in 32 256;do
 sizes=(1)
 if [[ $steps == 32 ]];then sizes=(1 2 4 8 16 32);fi
 qrun $mode --benchmark-only --label scan-$mode-$steps --batches "${sizes[@]}" --steps $steps --warmup 4 >$r/logs/scan-$mode-$steps.log 2>&1
 done
done
"$a" -m scripts.qwen_cache_check "$m" "$r/cache.jsonl" --formats int8 int4 e4m3 int4block int4prompt
for mode in fused native;do
    "$a" -m scripts.qwen_cache_check "$m" "$r/kv-$mode.jsonl" --weights "$mode" --formats int8
done
for tag in main small local;do
    case $tag in
        main) path=$m;;
        small) path=${QWEN_SMALL:-};;
        local) path=${QWEN_LOCAL:-};;
    esac
    [[ -n $path ]] || continue
    mkdir "$r/$tag"
    cp "$r/corpus.json" "$r/$tag/"
    for mode in bf16 fused native;do
        flags=()
        if [[ $mode == native ]];then flags=(--prepare-decode);fi
        "$a" -m scripts.qwen_acceptance "$path" "$r/$tag" "$mode" --objective-only "${flags[@]}"
    done
done
"$f" -m scripts.qwen_screen "$r"
PYTHONPATH="${PROFILE_PYTHONPATH:-$PYTHONPATH}" "$f" -m scripts.profile_qwen_projection "$m" "$r/profile.json"
"$f" -m scripts.quant_scheduler_check --source "$NATIVE_SOURCE" --step "$step" >"$r/logs/matched.log"
for steps in 4 20; do for recipe in bf16_baseline int4_qat int8_qat fp8_training mx_fp4_qat;do
run=$r/resume/${recipe}-$steps
"$f" -m scripts.quant_resume --source "$NATIVE_SOURCE" --step "$step" --output "$run" --steps $steps --recipe $recipe >$r/logs/${recipe}-$steps.log 2>&1
tail -1 $r/logs/${recipe}-$steps.log
done;done
replica cpu 2
"$a" -m scripts.qwen_ddp_check
sha256sum -c "$r/inputs.sha256"
"$f" -m pytest -q tests/test_{quantization_native,quantization_runtime,qwen_screen,continuous_batch,mx_quant}.py -ra
rc=0
if [[ ${FULL_REGRESSION:-1} == 1 ]];then
    "$f" -m pytest -q -ra --tb=short --continue-on-collection-errors --junitxml="$r/full.xml" >"$r/logs/full.log" 2>&1 || rc=$?
fi
(cd "$r"; find . -type f ! -name run.log ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
echo "Measurement only. See $r/screen.json and review all independent gates before promotion."
exit "$rc"
