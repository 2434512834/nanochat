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
"$f" -m scripts.quant_scheduler_check --source "$NATIVE_SOURCE" --step "$step" >"$r/logs/matched.log"
for steps in 4 20; do for recipe in bf16_baseline int4_qat int8_qat fp8_training mx_fp4_qat;do
run=$r/resume/${recipe}-$steps
"$f" -m scripts.quant_resume --source "$NATIVE_SOURCE" --step "$step" --output "$run" --steps $steps --recipe $recipe >$r/logs/${recipe}-$steps.log 2>&1
tail -1 $r/logs/${recipe}-$steps.log
done;done
replica cpu 2
"$f" -m pytest -q tests/test_{quantization_native,quantization_runtime,continuous_batch,mx_quant}.py -ra
rc=0
if [[ ${FULL_REGRESSION:-1} == 1 ]];then
    "$f" -m pytest -q -ra --tb=short --continue-on-collection-errors --junitxml="$r/full.xml" >"$r/logs/full.log" 2>&1 || rc=$?
fi
(cd "$r"; find . -type f ! -name run.log ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
echo "Native quantization results: $r"
exit "$rc"
