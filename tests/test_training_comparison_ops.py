"""Synthetic measurement fixtures for historical comparisons."""

import json
import math
import random

import pytest

from nanochat.training_ops.comparison import compare


def row(run="a", seed=1, value=1., **overrides):
    return dict(run_id=run, attempt_id=run + "-1", random_seed=seed, stage="sft",
                status="complete", source_checkpoint={"checkpoint_id": "parent", "step": 5},
                dataset_version={"sft_source": "a" * 64}, tokenizer_version="b" * 64,
                input_tokens=2048, supervised_tokens=1024, protocol={"id": "validation_v1"},
                budget={"steps": 2}, hardware={"device": "CPU"}, sampling={"mode": "greedy"},
                configuration={"model_seed": seed, "optimizer": "adamw"},
                metrics={"loss": value}) | overrides


def test_seed_weighting_interval_and_no_resampling_of_attempts():
    rng = random.getstate()
    report = compare([row("a", 1, 1), row("b", 1, 3), row("c", 2, 4), row("d", 3, 6),
                      row("b", 1, 0, status="paused", attempt_id="b-earlier")])
    assert random.getstate() == rng
    cohort, = report["cohorts"]
    assert len(cohort["run_ids"]) == 4
    assert cohort["seeds"] == [1, 2, 3]
    assert cohort["repeated_measurements"] == 1
    metric = cohort["metrics"]["loss"]
    assert metric["n"] == 3
    assert metric["mean"] == 4
    assert metric["median"] == 4
    assert metric["std"] == 2
    assert metric["coefficient_of_variation"] == .5
    assert metric["p90"] == metric["p95"] == 6
    low, high = metric["bootstrap_95pct_mean_interval"]
    assert 2 <= low <= 4 <= high <= 6
    assert len(report["excluded"]) == 1
    json.dumps(report, allow_nan=False)


def test_duplicate_question_cannot_gain_extra_votes_or_create_independent_runs():
    data = [row(str(i), i, v, model_id="same-model", question_id=q)
            for i, (v, q) in enumerate([(1, "q1"), (1, "q1"), (0, "q2"), (0, "q3")])]
    group, = compare(data)["cohorts"]
    assert group["unit"] == "question" and group["questions"] == 3
    assert group["repeated_measurements"] == 1
    assert group["metrics"]["loss"]["mean"] == pytest.approx(1 / 3)
    assert group["metrics"]["loss"]["bootstrap_95pct_mean_interval"] is None
    comparison, = compare(data + [dict(data[0], model_id="different-model")])["comparisons"]
    assert "different.question_set_sha256" in comparison["limits"]


def test_whole_model_reruns_are_not_independent_and_devices_split():
    data = [row(str(i), i, i, model_id="m", measurement_kind="inference") for i in range(4)]
    report = compare(data + [dict(data[0], hardware={"device": "A800"})])
    assert report["cohorts"][0]["metrics"]["loss"]["n"] == 1
    assert "different.hardware" in report["comparisons"][0]["limits"]


def test_controlled_changes_and_missing_provenance_are_explicit():
    pair = [row(value=2.), row("candidate", value=3., configuration={"optimizer": "muon"})]
    result, = compare(pair)["comparisons"]
    assert result["controls_match"]
    assert result["changes"]["loss"]["absolute"] == 1
    assert result["changes"]["loss"]["relative"] == .5
    assert set(result["configuration_changes"]) == {"optimizer"}
    assert "winner" not in result
    limited = compare([row(value=0.), row("candidate", supervised_tokens=49, protocol=None,
                                         dataset_version="data/dialogue")])["comparisons"][0]
    assert not limited["controls_match"]
    assert limited["changes"]["loss"]["relative"] is None
    assert "missing.protocol" in limited["limits"]
    assert "missing.dataset_version" in limited["limits"]
    assert "different.supervised_tokens" in limited["limits"]


def test_missing_identity_prevents_pooling_and_invalid_records_are_excluded():
    report = compare([row("a", value=math.nan), row("b", fixture=True), row("c", status="failed"),
                      row("d"), row("d", attempt_id="d-2"), row("e", seed=None), row("f", seed=None)])
    assert len(report["excluded"]) == 5
    assert len(report["cohorts"]) == 2
    assert "missing.random_seed" in report["comparisons"][0]["limits"]
    assert compare([])["baseline"] is None
    assert compare([row(measurement_kind="inference")])["cohorts"] == []
