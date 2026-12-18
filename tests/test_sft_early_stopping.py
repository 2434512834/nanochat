import pytest
import json

from scripts.chat_sft_core import advance_early_stopping, initial_early_stop_state


POLICY = dict(
    patience=2, min_delta=0.01, min_examples=4, min_targets=20,
    min_task_examples=2, expected_tasks={"MMLU", "GSM8K"},
)


def metrics(bpb, *, examples=4, targets=20, tasks=None, verified=True):
    return {
        "bpb": bpb, "evaluated_examples": examples, "valid_targets": targets,
        "coverage_verified": verified,
        "task_counts": tasks if tasks is not None else {"MMLU": 2, "GSM8K": 2},
    }


def test_resume_one_eligible_check_before_stop():
    policy = dict(POLICY, patience=3)
    state = initial_early_stop_state()
    for step in range(3):
        state, _ = advance_early_stopping(state, step, metrics(1.), **policy)
    assert not state["stopped"] and state["bad_evaluations"] == 2
    state, _ = advance_early_stopping(json.loads(json.dumps(state)), 3, metrics(1.), **policy)
    assert state["stopped"]


def test_early_stopping_counts_only_qualified_unique_evaluations():
    state = initial_early_stop_state()
    state, verdict = advance_early_stopping(state, 0, metrics(1.0), **POLICY)
    assert verdict["improved"] and state["best_step"] == 0
    state, verdict = advance_early_stopping(state, 1, metrics(0.9, examples=1), **POLICY)
    assert verdict["reason"] == "too_few_examples"
    assert state["best_step"] == 0 and state["bad_evaluations"] == 0
    state, verdict = advance_early_stopping(state, 2, metrics(0.9, tasks={"MMLU": 4}), **POLICY)
    assert state["ineligible_streak"] == 2
    assert verdict["reason"] == "missing_task_coverage"
    state, verdict = advance_early_stopping(state, 3, metrics(0.995), **POLICY)
    assert state["ineligible_streak"] == 0
    assert not verdict["improved"] and state["bad_evaluations"] == 1
    resumed = dict(state)
    resumed, verdict = advance_early_stopping(resumed, 3, metrics(0.8), **POLICY)
    assert verdict["reason"] == "already_counted"
    assert resumed["best_bpb"] == 1.0
    resumed, verdict = advance_early_stopping(resumed, 4, metrics(0.98), **POLICY)
    assert verdict["improved"] and resumed["best_step"] == 4
    assert resumed["bad_evaluations"] == 0
    resumed, _ = advance_early_stopping(resumed, 5, metrics(0.975), **POLICY)
    resumed, verdict = advance_early_stopping(resumed, 6, metrics(0.973), **POLICY)
    assert verdict["reason"] == "patience_exhausted" and resumed["stopped"]


def test_early_stopping_rejects_nonfinite_and_unverified_metrics():
    state = initial_early_stop_state()
    state, verdict = advance_early_stopping(state, 0, metrics(1.0, verified=False), **POLICY)
    assert verdict["reason"] == "coverage_unverified"
    assert state["best_step"] is None
    with pytest.raises(ValueError, match="finite"):
        advance_early_stopping(state, 1, metrics(float("nan")), **POLICY)
