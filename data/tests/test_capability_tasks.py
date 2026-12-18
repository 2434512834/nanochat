import hashlib
import json

import pytest

from data.capability_tasks import ATOMICS, COMPOSITIONS, SPLITS, UNKNOWN, generate_split, operation_result, write_dataset
from data.verifiable_tasks import load_split
from nanochat.fixed_eval import load_suite, scan_unseen_train_hashes, summarize_results


def test_everyday_training_and_structured_eval(tmp_path):
    from nanochat.fixed_eval import score_case

    root = tmp_path / "daily"
    manifest = write_dataset(root, train_count=6, dev_count=3, test_count=30, everyday=True)
    rows = load_split(root, "train", for_training=True)
    original, _ = generate_split("train", 6, 42)
    assert [row for row in rows if row in original] == original
    assert len(rows) == len(original) + 72
    cases, _ = load_suite(root / "test-eval.jsonl", expected_sha256=manifest["evaluation"]["test"]["sha256"])
    assert scan_unseen_train_hashes(cases, hash_file=root / "train-hashes.txt")["exact_overlap_checked"]
    answers = {case["answer"] for case in cases if case["domain"] == "missing_info"}
    assert UNKNOWN in answers and any(a.isdigit() for a in answers)
    case = next(c for c in cases if c["domain"] == "json_order")
    fields = json.loads(case["answer"])
    reordered = json.dumps(dict(reversed(list(fields.items()))))
    assert score_case(case, reordered)["normalized_correct"]
    for bad in [reordered + "。", '{"数量":2,' + reordered[1:],
                json.dumps(dict(fields, 数量=str(fields["数量"]))), "[]", '{"x":NaN}']:
        assert not score_case(case, bad)["normalized_correct"]


def test_capability_corpus_and_fixed_eval_round_trip(tmp_path):
    output = tmp_path / "capabilities"
    manifest = write_dataset(output, train_count=6, dev_count=3, test_count=3, seed=7)
    assert set(COMPOSITIONS["train"]).isdisjoint(COMPOSITIONS["dev"] + COMPOSITIONS["test"])
    assert {operation for route in COMPOSITIONS["dev"] + COMPOSITIONS["test"] for operation in route} == {
        route[0] for route in ATOMICS
    }
    assert operation_result("123", COMPOSITIONS["test"][0], 10) == "133"
    assert operation_result("123", ("reverse", "add"), 10) == "331"
    generated = {split: generate_split(split, count, 7)
                 for split, count in manifest["groups_per_family"].items()}
    hashes = {split: {case["source_hashes"][0] for case in cases}
              for split, (_, cases) in generated.items()}
    assert sum(len(group) for group in hashes.values()) == len(set.union(*hashes.values()))
    for split in SPLITS:
        assert load_split(output, split, for_training=split == "train") == generated[split][0]
    with pytest.raises(ValueError, match="train split"):
        load_split(output, "test", for_training=True)

    cases, _ = load_suite(output / "test-eval.jsonl", expected_sha256=manifest["evaluation"]["test"]["sha256"])
    overlap = scan_unseen_train_hashes(cases, hash_file=output / "train-hashes.txt")
    assert overlap["exact_overlap_checked"]
    assert overlap["unseen_cases_checked"] == len(cases)
    predictions = {case["id"]: case["answer"] for case in cases}
    report = summarize_results(cases, predictions)
    assert report["overall"]["accuracy"] == 1
    assert report["episodes"]["total"] == report["episodes"]["all_correct"] == 3
    assert report["contrasts"]["total"] == report["contrasts"]["all_correct"] == 3

    missing = next(case for case in cases if case["domain"] == "grounding_missing")
    assert missing["answer"] == UNKNOWN
    original = next(case for case in cases if case.get("contrast_id") == missing["contrast_id"]
                    and case["domain"] == "grounding_original")
    predictions[missing["id"]] = original["answer"]
    report = summarize_results(cases, predictions)
    assert report["by_domain"]["grounding_original"]["accuracy"] == 1
    assert report["contrasts"]["all_correct"] == 2
    incomplete = [case for case in cases
                  if case.get("contrast_id") != missing["contrast_id"] or case is missing]
    incomplete_path = tmp_path / "incomplete.jsonl"
    incomplete_bytes = "".join(json.dumps(case) + "\n" for case in incomplete).encode()
    incomplete_path.write_bytes(incomplete_bytes)
    with pytest.raises(ValueError, match="requires different answers"):
        load_suite(incomplete_path, expected_sha256=hashlib.sha256(incomplete_bytes).hexdigest())

    # File-level digest alone cannot admit changed labels when the generator identity is unchanged.
    path = output / "train.jsonl"
    rows = generated["train"][0]
    rows[0]["messages"][-1]["content"] = "bad label"
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(payload)
    manifest["files"]["train"]["sha256"] = hashlib.sha256(payload).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="generator and seed"):
        load_split(output, "train", for_training=True)
