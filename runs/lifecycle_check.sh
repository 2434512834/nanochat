#!/usr/bin/env bash
# Offline plan and isolated CPU diagnostic. No production run or publication.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="${NANOCHAT_TRAIN_PYTHON:-python}"
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1
"$python" -m scripts.launch_text a800 --no-teacher --dry-run \
    --mid-budget runs/mid_coverage.example.json --stage-budgets runs/stage_budgets.example.json
"$python" -m pytest -q tests/test_lifecycle_budget.py tests/test_lifecycle_review.py
"$python" -m scripts.lifecycle_smoke "${1:?Supply a fresh CPU diagnostic directory}"
