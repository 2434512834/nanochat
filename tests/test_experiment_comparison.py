import copy

import pytest

from nanochat.experiment_comparison import compare_paired_runs, promotion_decision


def run(condition, seed, score):
    return {
        "condition": condition, "seed": seed,
        "controls": {
            "data_sha256": "data", "tokenizer_sha256": "tok",
            "budget_tokens": 1000, "schedule_sha256": "schedule",
            "evaluation_protocol_sha256": "eval", "stage": "screening",
        },
        "effective_config": {
            "attention_backend": "sdpa" if condition == "baseline" else "fa2",
            "compute_dtype": "bfloat16", "world_size": 1,
        },
        "metrics": {"accuracy": score},
    }


def test_paired_ablation_reports_differences_and_exploratory_scope():
    records = [run("baseline", 1, 0.4), run("candidate", 1, 0.5),
               run("baseline", 2, 0.6), run("candidate", 2, 0.7)]
    result = compare_paired_runs(records, changed_factor="attention_backend", metric="accuracy")
    assert result["pairs"] == 2
    assert result["mean_difference"] == pytest.approx(0.1)
    assert result["interpretation"] == "screening only"
    assert result["bootstrap_95pct_mean_interval"] is None


def test_promotion_requires_frozen_seeds_quality_and_cost():
    records = []
    for seed in range(3):
        candidate = run("candidate", seed, .4)
        candidate["metrics"]["device_seconds"] = 10
        records.extend((run("baseline", seed, .5), candidate))
    args = dict(changed_factor="attention_backend", metric="accuracy", seeds=[0, 1, 2],
                direction="lower", min_gain=.05, max_candidate_seconds=30)
    assert promotion_decision(records, **args)["promote"]
    assert promotion_decision(records[:-1], **args)["missing_runs"] == [{"seed": 2, "condition": "candidate"}]
    assert promotion_decision(records, **(args | {"direction": "higher"}))["reason"] == "quality_threshold_not_met"
    assert promotion_decision(records, **(args | {"max_candidate_seconds": 29}))["reason"] == "cost_ceiling_exceeded"


def test_ablation_rejects_changed_controls_or_multiple_factors():
    baseline = run("baseline", 1, 0.4)
    candidate = run("candidate", 1, 0.5)
    changed_budget = copy.deepcopy(candidate)
    changed_budget["controls"]["budget_tokens"] = 2000
    with pytest.raises(ValueError, match="budget_tokens"):
        compare_paired_runs([baseline, changed_budget],
                            changed_factor="attention_backend", metric="accuracy")
    changed_precision = copy.deepcopy(candidate)
    changed_precision["effective_config"]["compute_dtype"] = "float16"
    with pytest.raises(ValueError, match="expected only"):
        compare_paired_runs([baseline, changed_precision],
                            changed_factor="attention_backend", metric="accuracy")
    with pytest.raises(ValueError, match="paired seed"):
        compare_paired_runs([baseline, candidate, run("baseline", 2, 0.5)],
                            changed_factor="attention_backend", metric="accuracy")
    second_base = run("baseline", 2, 0.5)
    second_candidate = run("candidate", 2, 0.6)
    second_base["controls"]["evaluation_protocol_sha256"] = "other-eval"
    second_candidate["controls"]["evaluation_protocol_sha256"] = "other-eval"
    with pytest.raises(ValueError, match="across paired repetitions"):
        compare_paired_runs([baseline, candidate, second_base, second_candidate],
                            changed_factor="attention_backend", metric="accuracy")
