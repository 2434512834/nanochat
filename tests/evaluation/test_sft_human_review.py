import json

import pytest

from scripts.evaluation.sft_human_review import export_pairs, summarize
from scripts.evaluation.review_statistics import grouped_interval, kappa, ordinal_alpha


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_blind_review_is_reproducible_and_rejects_duplicate_scores(tmp_path):
    context = [{"role": "user", "content": "Question?"}]
    sample = {
        "case": 1, "history": "reference", "message_index": 1,
        "base": {"status": "generated", "context": context, "generation": "First", "exact_match": False},
        "sft": {"status": "generated", "context": context, "generation": "Second", "exact_match": True},
    }
    report = write_json(tmp_path / "comparison.json", {
        "schema": "nanochat.sft_final_comparison.v1", "test_plan_fingerprint": "fixture",
        "base_checkpoint": {"model_tag": "secret"},
        "turns": [sample],
    })
    one, two = tmp_path / "one", tmp_path / "two"
    export_pairs(report, one, 17)
    export_pairs(report, two, 17)
    bundle_path = one / "review.json"
    assert bundle_path.read_bytes() == (two / "review.json").read_bytes()
    bundle = json.loads(bundle_path.read_bytes())
    assert "secret" not in bundle_path.read_text()
    assert "base_checkpoint" not in bundle
    sample_id = bundle["samples"][0]["sample_id"]
    reviews = tmp_path / "ratings.jsonl"
    rating = {
        "reviewer": "reviewer1", "sample_id": sample_id, "bundle_fingerprint": bundle["fingerprint"],
        "scores": {"A": {"correctness": 4, "emotional_appropriateness": "N/A"}, "B": {"correctness": 2}},
        "preference": "A",
    }
    reviews.write_text(json.dumps(rating))
    output = tmp_path / "summary.json"
    summarize(bundle_path, one / "private-key.json", [reviews], output)
    result = json.loads(output.read_bytes())
    assert result["dimensions"]["emotional_appropriateness"]["not_applicable"] == 1
    assert result["dimensions"]["emotional_appropriateness"]["missing"] == 1
    assert result["dimensions"]["correctness"]["paired_conversations"] == 1
    assert result["dimensions"]["correctness"]["conversation_bootstrap_ci95"] is None
    reviews.write_text("\n".join([json.dumps(rating)] * 2))
    with pytest.raises(ValueError, match="duplicate review"):
        summarize(bundle_path, one / "private-key.json", [reviews], tmp_path / "duplicate.json")


def test_degenerate_agreement_and_conversation_bootstrap():
    from random import Random

    assert kappa([(5, 5), (5, 5)], weighted=True) is None
    assert ordinal_alpha([[5, 5], [5, 5]]) is None
    assert kappa([(1, 1), (5, 5)], weighted=True) == 1
    assert ordinal_alpha([[1, 1], [5, 5]]) == 1
    assert grouped_interval({1: [0], 2: [1]}, Random(7)) == grouped_interval(
        {1: [0] * 20, 2: [1]}, Random(7)
    )


def test_generation_metrics_distinct_bigrams_do_not_cross_turns():
    from scripts.evaluation.generation_metrics import GenerationMetrics

    metrics = GenerationMetrics()
    for text, finish in [("哈哈", "eos"), ("哦", "max_new_tokens")]:
        metrics.add({"status": "generated", "generation": text, "finish_reason": finish,
                     "generated_tokens": len(text)})
    metrics.add({"status": "context_limit"})
    report = metrics.report()
    assert report["planned_responses"] == 3
    assert report["normal_stop_rate"] == 0.5
    assert report["length_truncation_rate"] == 0.5
    assert report["distinct_1"] == 2 / 3
    assert report["distinct_2"] == 1
    assert report["distinct_1_macro"] == 0.75
    assert report["distinct_2_macro"] == 1
