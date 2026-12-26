#!/usr/bin/env bash
# Run from an isolated directory containing base/, src/ and bench.py.
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_COMPILE_DISABLE=1 NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1
root=$PWD
mkdir pairs
for i in {1..10}; do
    if (( i % 2 )); then arms=(base src); else arms=(src base); fi
    for arm in "${arms[@]}"; do
        ( cd "$root/$arm"
          PYTHONPATH="$PWD" python "$root/bench.py" "$root/pairs/$i-$arm.json" )
    done
done
