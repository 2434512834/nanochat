#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
exec env PYTHONPATH="$repo" "${NANOCHAT_RUNNER_PYTHON:-python3}" "$repo/scripts/final_single_gpu_acceptance.py" "$@"
