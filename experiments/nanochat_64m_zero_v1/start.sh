#!/usr/bin/env bash
set -euo pipefail
work=$(realpath "$1")
python=${MINIMIND_PYTHON:?Set MINIMIND_PYTHON to the Linux training environment}
cd "$work/source"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
record_exit() { printf '%s\n' "$?" > "$work/pipeline.exit"; }
trap record_exit EXIT
while tmux has-session -t nanochat-zero-prepare 2>/dev/null; do
    sleep 10
done
test -s "$work/sft-data.sha256"
test "$(cat "$work/tests.exit")" = 0
CUDA_VISIBLE_DEVICES= "$python" -m experiments.nanochat_64m_zero_v1.audit "$work"
"$python" -m experiments.nanochat_64m_zero_v1.run "$work"
