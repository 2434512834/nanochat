import hashlib
import json
import random
import re
from collections import defaultdict

import pytest

from data.capability_tasks import ATOMICS, COMPOSITIONS, SPLITS, UNKNOWN, generate_split, operation_result, write_dataset
from data.verifiable_tasks import load_split
from nanochat.fixed_eval import load_suite, scan_unseen_train_hashes, summarize_results


def test_binding_evidence_splits_and_sft_reconstruction(tmp_path):
    root = tmp_path / "paired"
    original = tmp_path / "old"
    settings = dict(train_count=12, dev_count=12, test_count=12, everyday=True, seed=7)
    before = random.getstate()
    assert "binding" not in write_dataset(original, **settings)
    manifest = write_dataset(root, binding=True, **settings)
    assert random.getstate() == before
    assert manifest["binding"] is True
    seen_names, seen_codes, seen_rewrites = set(), set(), set()
    for split in SPLITS:
        rows = load_split(root, split, for_training=split == "train")
        path = root / f"{split}.jsonl"
        unchanged = [line for line in path.read_bytes().splitlines(keepends=True)
                     if not json.loads(line)["task"].startswith("binding_")]
        assert b"".join(unchanged) == (original / path.name).read_bytes()
        paired = [row for row in rows if row["task"].startswith("binding_")]
        assert len(paired) == 8 * settings[f"{split}_count"]
        names, codes, rewrites = set(), set(), set()
        families = defaultdict(list)
        for row in paired:
            prompt, target = row["messages"]
            assert prompt["role"] == "user"
            assert target == {"role": "assistant", "content": row["answer"]}
            evidence, query = prompt["content"].split("\n")
            lookup = dict(re.findall(r"(..)的取件码是([0-9]{4})。", evidence))
            links = dict(re.findall(r"(..)的包裹在(.)柜。", evidence))
            assert len(lookup) == 2
            assert len(links) == (2 if row["task"].startswith("binding_two_hop") else 0)
            name, = (key for key in links or lookup if key in query)
            assert lookup[links[name] + "柜" if links else name] == row["answer"]
            families[row["group_id"]].append((evidence, name, query))
            names.add(name)
            codes.add(row["answer"])
            if row["task"].endswith("_rewrite"):
                rewrites.add(query.replace(name, "{}"))
        for family in families.values():
            assert len(family) == 4 and len({evidence for evidence, _, _ in family}) == 1
            assert len({name for _, name, _ in family}) == 2
            assert len({query for _, _, query in family}) == 4
        assert rewrites and not (seen_names & names or seen_codes & codes or seen_rewrites & rewrites)
        seen_names.update(names)
        seen_codes.update(codes)
        seen_rewrites.update(rewrites)

    path = root / "train.jsonl"
    tampered = load_split(root, "train")
    tampered[-1]["messages"][-1]["content"] = tampered[-1]["answer"] = tampered[-2]["answer"]
    payload = "".join(json.dumps(row) + "\n" for row in tampered).encode()
    path.write_bytes(payload)
    manifest["files"]["train"]["sha256"] = hashlib.sha256(payload).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="generator and seed"):
        load_split(root, "train", for_training=True)


def test_binding_rejects_duplicate_manifest_and_label_keys(tmp_path):
    root = tmp_path / "paired"
    manifest = write_dataset(root, binding=True, train_count=3, dev_count=1, test_count=1)
    path = root / "manifest.json"
    path.write_text('{"binding":false,' + json.dumps(manifest)[1:])
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_split(root, "train", for_training=True)
    rows = root / "train.jsonl"
    payload = b'{"answer":"ambiguous",' + rows.read_bytes()[1:]
    rows.write_bytes(payload)
    manifest["files"]["train"]["sha256"] = hashlib.sha256(payload).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_split(root, "train", for_training=True)


def test_varying_queries_preserves_evidence_and_held_out_bytes(tmp_path):
    options = dict(binding=True, train_count=24, dev_count=2, test_count=2)
    fixed, varied = tmp_path / "fixed", tmp_path / "varied"
    original = write_dataset(fixed, **options)
    updated = write_dataset(varied, **options, varied_queries=True)
    assert original["evaluation"] == updated["evaluation"]
    assert all(original["files"][split] == updated["files"][split] for split in ("dev", "test"))
    changed = 0
    for a, b in zip(load_split(fixed, "train"), load_split(varied, "train"), strict=True):
        if a == b:
            continue
        assert a["task"].startswith("binding_") and a["task"].endswith("_rewrite")
        assert a["group_id"] == b["group_id"] and a["answer"] == b["answer"]
        assert a["messages"][0]["content"].split("\n")[0] == b["messages"][0]["content"].split("\n")[0]
        changed += 1
    assert changed > 0
    with pytest.raises(ValueError, match="require --binding"):
        generate_split("train", 1, 42, varied_queries=True)


def test_binding_fixed_eval_pair_metrics_and_invalid_evidence(tmp_path):
    root = tmp_path / "paired"
    manifest = write_dataset(root, train_count=3, dev_count=1, test_count=2, binding=True)
    suite = root / "test-eval.jsonl"
    cases, _ = load_suite(suite, expected_sha256=manifest["evaluation"]["test"]["sha256"])
    assert scan_unseen_train_hashes(cases, hash_file=root / "train-hashes.txt")["exact_overlap_checked"]
    predictions = {case["id"]: case["answer"] for case in cases}
    paired = [case for case in cases if case.get("contrast_kind") == "binding"]
    for case in paired:
        predictions[case["id"]] = re.search(r"[0-9]{4}", case["messages"][0]["content"])[0]
    report = summarize_results(cases, predictions)
    assert report["contrasts"]["all_correct"] == 2  # Only the grounding groups pass.
    assert len(report["binding"]) == 4
    for domain, stats in report["binding"].items():
        assert report["by_domain"][domain]["accuracy"] == 0.5
        assert stats == dict(pairs=2, both_correct=0, both_accuracy=0, distractor_errors=2,
                             distractor_rate=0.5, mixed_digits=0)

    first, second = paired[:2]
    predictions = {case["id"]: case["answer"] for case in (first, second)}
    generations = {key: dict(completion=value, finish_reason="eos", generated_tokens=5,
                             visible_output_tokens=4, tool_tokens=0, tool_call_count=0,
                             tool_success_count=0, tool_failure_count=0, repeated_3gram_ratio=0.,
                             replacement_character_count=0) for key, value in predictions.items()}
    for reason in ("length", "bos", "eos"):
        generations[second["id"]]["finish_reason"] = reason
        result = summarize_results([first, second], predictions, generation_info=generations)
        stats = result["binding"][first["domain"]]
        assert stats["both_correct"] == 1
        assert stats["both_correct_eos"] == int(reason == "eos")

    first["messages"][0]["content"] = "篡改证据。" + first["messages"][0]["content"]
    payload = "".join(json.dumps(case) + "\n" for case in (first, second)).encode()
    suite.write_bytes(payload)
    with pytest.raises(ValueError, match="shared evidence"):
        load_suite(suite, expected_sha256=hashlib.sha256(payload).hexdigest())


def test_binding_mixed_digits_and_leading_zeros():
    _, cases = generate_split("dev", 1, 7, binding=True)
    pair = [case for case in cases if case["domain"] == "binding_direct"]
    first, second = pair
    first["answer"], second["answer"] = "0479", "4803"
    for prediction, mixed in (("4879", 1), ("479", 0), ("0479 ", 0), ("9999", 0)):
        report = summarize_results(pair, {first["id"]: prediction, second["id"]: "4803"})
        assert report["binding"]["binding_direct"]["mixed_digits"] == mixed
        assert report["overall"]["correct"] == 1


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
