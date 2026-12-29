#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

case "${1:-}" in
    base) module=scripts.base_train ;;
    sft) module=scripts.chat_sft ;;
    *) printf 'Usage: bash runs/train_cpu.sh {base|sft} [training options]\n' >&2; exit 2 ;;
esac
shift

python=${CPU_TRAIN_PYTHON:-"$repo/.venv/bin/python"}
ranks=${CPU_TRAIN_RANKS:-1}
if [[ ! $ranks =~ ^[1-9][0-9]*$ ]]; then
    printf 'CPU_TRAIN_RANKS must be a positive integer\n' >&2
    exit 2
fi
threads=${CPU_TRAIN_THREADS:-1}
for ((i=1; i<=$#; i++)); do
    option=${!i}
    case "$option" in
        --cpu-threads=*) threads=${option#*=} ;;
        --cpu-threads) next=$((i+1)); threads=${!next:-} ;;
        --device-type|--device-type=*)
            printf 'The CPU launcher sets --device-type=cpu\n' >&2
            exit 2 ;;
    esac
done
if [[ ! $threads =~ ^[1-9][0-9]*$ ]]; then
    printf 'CPU threads must be a positive integer\n' >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
placement=()
if [[ -n ${CPU_TRAIN_NUMA_NODE:-} ]]; then
    placement=(numactl --cpunodebind="$CPU_TRAIN_NUMA_NODE" --membind="$CPU_TRAIN_NUMA_NODE")
fi
if (( ranks > 1 )); then
    exec "${placement[@]}" "$python" -m torch.distributed.run --standalone --nproc-per-node="$ranks" \
        --module "$module" --device-type=cpu --cpu-profile=auto --cpu-threads="$threads" --cpu-data-parallel "$@"
fi
exec "${placement[@]}" "$python" -m "$module" --device-type=cpu --cpu-profile=auto --cpu-threads="$threads" "$@"
