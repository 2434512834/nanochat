#!/usr/bin/env bash
# Single GPU. Use the slowest representative measured step including periodic overhead.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${A800_STEP_MS:?Set A800_STEP_MS from BASE and SFT pilot runs on this device}"
[[ $A800_STEP_MS =~ ^[1-9][0-9]{0,5}$ ]] || exit 2
export BASE_STEPS=${BASE_STEPS:-5000} SFT_STEPS=${SFT_STEPS:-200}
[[ $BASE_STEPS =~ ^[1-9][0-9]{0,7}$ && $SFT_STEPS =~ ^[1-9][0-9]{0,7}$ ]] || exit 2
if (( BASE_STEPS * A800_STEP_MS > 9000000 || SFT_STEPS * A800_STEP_MS > 3600000 )); then
    echo "Projected steps exceed the BASE (9000s) or SFT (3600s) allocation" >&2
    exit 2
fi
export NANOCHAT_GPU_BUDGET_HOURS=6 NANOCHAT_BUDGET_RESERVE_SECONDS=1200
export NANOCHAT_BUDGET_EXPECTED_STEP_SECONDS=$(( (A800_STEP_MS + 999) / 1000 ))
export NANOCHAT_4060_CONFIG=runs/4060.yaml NANOCHAT_4060_PROFILE=formal
exec bash runs/4060.sh
