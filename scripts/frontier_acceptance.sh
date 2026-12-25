#!/usr/bin/env bash
# Run from an activated Linux environment. No distributed launcher or downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -v RANK || -v LOCAL_RANK || -v WORLD_SIZE || $# -gt 1 ]]; then
    echo "Run in a single unlaunched process with one optional mode." >&2
    exit 2
fi
mode=${1:-cpu}
case "$mode" in
    cpu|smoke) export CUDA_VISIBLE_DEVICES="" ;;
    cuda)
        if [[ ! ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]]; then
            echo "Set CUDA_VISIBLE_DEVICES to one authorized GPU index." >&2
            exit 2
        fi ;;
    *) echo "Use smoke, cpu or cuda" >&2; exit 2 ;;
esac
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1
export WANDB_MODE=disabled OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
unset NANOCHAT_DTYPE
mkdir -p outputs
out=$(mktemp -d outputs/frontier-run.XXXXXXXX)
export NANOCHAT_BASE_DIR="$PWD/$out/sandbox"
mkdir "$NANOCHAT_BASE_DIR"
echo "Evidence in $out"
check() {
    local label=$1
    shift
    python -m pytest -p no:cacheprovider -q -rs --tb=short "$@" 2>&1 | tee "$out/$label.log"
}
if [[ $mode == cuda ]]; then
    python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1'
    check mid-sft tests/test_frontier_mid_sft.py::test_mid_real_update_and_repetition_gate tests/test_frontier_mid_sft.py::test_local_sft_cycle_cuda
    for kind in strict ordinary; do
        extra=()
        if [[ $kind == ordinary ]]; then extra=(--ordinary); fi
        python -u tests/frontier_replay.py --device cuda --steps 4 --dsa torch \
            --out "$out/$kind" "${extra[@]}" 2>&1 | tee "$out/$kind.log"
    done
elif [[ $mode == smoke ]]; then
    check capacity tests/test_frontier_capacity.py
    python -m scripts.frontier_capacity --json > "$out/capacity.json"
    check evidence tests/test_strict_evidence.py tests/test_diverse_facts.py
else
    check core \
        data/tests/test_capability_tasks.py \
        tests/test_strict_evaluation.py \
        tests/test_strict_run.py \
        tests/test_run_matrix.py \
        tests/test_facts_review.py \
        tests/test_launch_text.py \
        tests/test_sft_recipe_resume.py \
        tests/test_lifecycle_budget.py::test_formal_run_needs_measured_primary_budget \
        tests/test_lifecycle_budget.py::test_replay_cannot_replace_primary \
        tests/test_formal_plan.py::test_formal_residual_options \
        tests/test_formal_plan.py::test_formal_tasks \
        tests/test_chat_sft_offline.py::test_sft_offline_preflight_is_inert_online \
        tests/test_dsa.py \
        tests/test_frontier_mid_sft.py \
        tests/test_text_lifecycle.py::test_cycle_sft_fresh_resume_and_pending_report \
        tests/test_lifecycle_regressions.py \
        tests/test_strict_evidence.py \
        tests/test_diverse_facts.py
    check capacity tests/test_frontier_capacity.py
    check faults \
        tests/test_checkpoint_faults.py::test_enospc_after_preflight_preserves_previous_step_and_allows_retry \
        tests/test_checkpoint_faults.py::test_concurrent_saves_publish_only_one_verified_step \
        tests/test_checkpoint_faults.py::test_quarantine_preserves_rejected_boundary_and_allows_republication \
        tests/test_checkpoint_faults.py::test_retention_ignores_invalid_metadata_in_campaign_quarantine \
        tests/test_checkpoint_faults.py::test_invalid_state_cannot_publish_an_unloadable_step \
        tests/test_checkpoint_faults.py::test_process_exit_between_payload_and_commit_preserves_previous_step \
        tests/test_checkpoint_faults.py::test_base_target_weighting_contract_is_required_for_exact_resume \
        tests/test_checkpoint_faults.py::test_base_rng_corruption_is_rejected_before_optimizer_restore
    NANOCHAT_RUN_SFT_TRAJECTORY=1 check recipe tests/test_sft_recipe_resume.py
    python -m scripts.frontier_capacity --json > "$out/capacity.json"
fi
