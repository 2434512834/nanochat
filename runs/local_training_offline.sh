#!/usr/bin/env bash
# Fixed offline validation on one explicitly named device. Never start a formal training run.
set -euo pipefail
case ${1:-} in
  4060|a100|a800) gpu=$1 ;;
  *) echo "Usage: bash runs/local_training_offline.sh {4060|a100|a800} new-output-dir [--smoke]" >&2; exit 2 ;;
esac
out=${2:?Provide a new output directory}
if [[ $out != /* ]]; then out="$PWD/$out"; fi
if (( $# > 3 )) || [[ ${3:-} != "" && $3 != --smoke ]]; then exit 2; fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f SOURCE.SHA256 ]]; then sha256sum --quiet --check SOURCE.SHA256; fi
python - "$gpu" <<'PY'
import sys, torch, triton
from nanochat.gpu_profiles.detect import resolve
if torch.cuda.device_count() != 1:
    raise SystemExit("Expose exactly one GPU")
name = torch.cuda.get_device_name()
profile = resolve(sys.argv[1], name, torch.cuda.get_device_capability())
print(name, profile.sm, torch.__version__, torch.version.cuda, triton.__version__)
PY
mkdir -- "$out"
python -m experiments.local_training.dependencies > "$out/dependencies.json"
python -m pytest -q tests/test_indexed_training.py tests/test_dsa.py tests/test_dsa_deterministic_bf16.py \
    tests/test_frontier_dsa_regressions.py --junitxml="$out/tests.xml"
python -m experiments.local_training.numeric --out "$out/numeric.jsonl"
if [[ ${3:-} == --smoke ]]; then
    python -m experiments.local_training.train --model d32 --length 512 --batch 1 \
        --mode native compact indexed --warmup 1 --steps 2 --repeat 1 --out "$out/one-layer.jsonl"
    echo "Smoke check only. No performance or numerical acceptance."
    exit 0
fi
python -m experiments.local_training.numeric --model small --length 2048 --batch 1 --out "$out/fork-small.jsonl"
python -m experiments.local_training.tune --cache "$out/tuning"
python -m experiments.local_training.train --model small --length 2048 --batch 1 \
    --mode native compact indexed --out "$out/small.jsonl"
python -m experiments.local_training.train --model d32 --length 2048 --batch 1 \
    --mode native compact indexed --out "$out/one-layer.jsonl"
python -m experiments.local_training.train --model tiny --length 4096 --batch 2 \
    --mode native indexed --out "$out/long.jsonl"
python -m experiments.local_training.summarize "$out" > "$out/summary.json"
echo "Measurements saved. Compare gradients, updates and replay before any promotion."
