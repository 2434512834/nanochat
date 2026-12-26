import pytest
import torch

from scripts.post_training_audit import check_objective, check_progress


@pytest.mark.parametrize("value", [True, 0, 1.5, 3, float("nan"), torch.tensor([2, 2])])
def test_reject_corrupt_progress(value):
    check_progress([{"step": 1}, {"step": torch.tensor(2.0)}], 2)
    with pytest.raises(ValueError):
        check_progress([{"step": value}, {"step": 2}], 2)
    with pytest.raises(ValueError):
        check_progress([{"step": 1}], 2)


def grpo():
    metrics = {"validation": {"loss": 0.25, "verified_accuracy": 0.5}}
    return {
        "settings": {
            "steps": 2,
            "verifier": "instruction",
            "advantage": "grpo",
            "policy_epochs": 1,
        },
        "objective": "rlvr",
        "before": metrics,
        "after": metrics,
        "budget": {
            "active_trajectories": 4,
            "sampled_trajectories": 6,
            "policy_tokens": 11,
            "optimizer_update_tokens": 11,
            "successful_updates": 2,
        },
    }


@pytest.mark.parametrize(
    "patch",
    [
        {"successful_updates": 0},
        {"active_trajectories": 7},
        {"active_trajectories": 0},
        {"optimizer_update_tokens": 10},
        {"policy_tokens": -1},
        {"policy_tokens": True},
    ],
)
def test_refuse_false_grpo_evidence(patch):
    record = grpo()
    check_objective(record, 2)
    record["budget"].update(patch)
    with pytest.raises(ValueError):
        check_objective(record, 2)


@pytest.mark.parametrize("objective", ["ipo", "simpo", "orpo", "kto", "dpo"])
def test_pair_contract(objective):
    record = grpo()
    record.update(
        objective=objective,
        source="one",
        reference="one",
        settings={"steps": 2, "preference": objective},
    )
    metrics = record["after"]["validation"]
    metrics.update(preference_count=2, preference_decisive_count=1)
    check_objective(record, 2)
    if objective in {"ipo", "dpo", "kto"}:
        with pytest.raises(ValueError, match="Reference"):
            check_objective(dict(record, reference="two"), 2)
    with pytest.raises(ValueError):
        check_objective(record, 1)
    metrics.update(preference_decisive_count=3)
    with pytest.raises(ValueError):
        check_objective(record, 2)


@pytest.mark.parametrize("loss", [float("nan"), float("inf"), True])
def test_distill_final_metrics(loss):
    record = grpo()
    record.update(objective="response_ce")
    record["after"]["validation"]["loss"] = loss
    with pytest.raises(ValueError):
        check_objective(record, 2)
