import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.fixed_eval import (
    check_unseen_exact_overlap,
    fingerprint_protocol,
    load_suite,
    load_train_hashes_file,
    load_train_hashes_from_dataset,
    score_completion,
    score_case,
    sha256_file,
    summarize_results,
)


def _case(case_id, *, domain="zh", slice_name="fixed", metric="exact", answer="答案",
          source_hashes=None):
    return {
        "id": case_id, "domain": domain, "slice": slice_name, "metric": metric,
        "messages": [{"role": "system", "content": "简短回答"},
                     {"role": "user", "content": "请回答这个问题。"}],
        "answer": answer, "source_hashes": source_hashes or [],
    }


def _write_suite(path, cases):
    path.write_text("".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases),
                    encoding="utf-8")
    return sha256_file(path)


def test_pinned_suite_exact_overlap_and_domain_reports(tmp_path):
    unseen_hash = hashlib.sha256(b"unseen source").hexdigest()
    other_hash = hashlib.sha256(b"train source").hexdigest()
    suite_path = tmp_path / "suite.jsonl"
    digest = _write_suite(suite_path, [
        _case("zh-1"),
        _case("math-1", domain="math", slice_name="unseen", metric="numeric_last",
              answer="2", source_hashes=[unseen_hash]),
    ])
    cases, actual = load_suite(suite_path, expected_sha256=digest)
    assert actual == digest
    assert check_unseen_exact_overlap(cases, {other_hash}) == {
        "exact_overlap_checked": True, "unseen_cases_checked": 1, "train_hash_count": 1,
    }
    report = summarize_results(cases, {"zh-1": "  答案\n", "math-1": "过程：1 + 1 = 2"})
    assert report["overall"] == {"correct": 2, "total": 2, "accuracy": 1.0}
    assert report["by_domain"]["math"] == {"correct": 1, "total": 1, "accuracy": 1.0}
    assert report["by_slice"]["unseen"] == {"correct": 1, "total": 1, "accuracy": 1.0}
    assert report["by_domain_slice"]["math"]["unseen"]["accuracy"] == 1.0
    assert [item["id"] for item in report["items"]] == ["zh-1", "math-1"]

    with pytest.raises(ValueError, match="exact train-source hash overlap"):
        check_unseen_exact_overlap(cases, {unseen_hash})
    with pytest.raises(ValueError, match="Unseen cases require"):
        check_unseen_exact_overlap(cases, None)
    with pytest.raises(ValueError, match="Predictions must match"):
        summarize_results(cases, {"zh-1": "答案"})


def test_suite_bytes_and_schema_are_enforced(tmp_path):
    path = tmp_path / "suite.jsonl"
    digest = _write_suite(path, [_case("same")])
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_suite(path, expected_sha256=digest)
    digest = _write_suite(path, [_case("same"), _case("same")])
    with pytest.raises(ValueError, match="duplicate id"):
        load_suite(path, expected_sha256=digest)
    digest = _write_suite(path, [_case("unseen", slice_name="unseen")])
    with pytest.raises(ValueError, match="source_hashes"):
        load_suite(path, expected_sha256=digest)
    bad = _case("bad", metric="numeric_last", answer="two")
    digest = _write_suite(path, [bad])
    with pytest.raises(ValueError, match="invalid numeric answer"):
        load_suite(path, expected_sha256=digest)
    bad = _case("bad")
    bad["messages"][-1]["role"] = "assistant"
    digest = _write_suite(path, [bad])
    with pytest.raises(ValueError, match="invalid role/content"):
        load_suite(path, expected_sha256=digest)


def test_train_hash_inputs_and_protocol_identity(tmp_path):
    digest = hashlib.sha256(b"document").hexdigest()
    hash_file = tmp_path / "train.sha256"
    hash_file.write_text(digest + "\n", encoding="utf-8")
    assert load_train_hashes_file(hash_file) == {digest}
    train = tmp_path / "converted" / "train"
    train.mkdir(parents=True)
    pq.write_table(pa.table({"raw_sha256": [digest], "normalized_sha256": [digest]}),
                   train / "part.parquet")
    assert load_train_hashes_from_dataset(train.parent) == {digest}

    arguments = {"suite_sha256": digest, "tokenizer_sha256": "tokenizer",
                 "checkpoint_id": "model-a", "settings": {"max_new_tokens": 8}}
    first = fingerprint_protocol(**arguments)
    second = fingerprint_protocol(**{**arguments, "checkpoint_id": "model-b"})
    assert first["protocol_sha256"] == second["protocol_sha256"]
    assert first["run_sha256"] != second["run_sha256"]


def test_scoring_rules_are_explicit():
    assert score_completion("exact", "é", "  e\u0301  ")
    assert not score_completion("exact", "2", "答案是 2")
    assert score_completion("numeric_last", "2.0", "先算 1，再得到 2")
    assert not score_completion("numeric_last", "2", "答案是 3")
    assert not score_completion("numeric_last", "2", "没有数字")


def test_versioned_task_rules_report_strict_and_normalized_separately(tmp_path):
    cases = [
        {**_case("copy", answer="Ab 01"), "scoring_rule": "literal_v2"},
        {**_case("unicode", answer="é"), "scoring_rule": "nfc_trim_v2"},
        {**_case("zh", answer="北京"), "scoring_rule": "zh_short_v2"},
        {**_case("number", answer="-02.0"), "scoring_rule": "decimal_literal_v2"},
    ]
    suite = tmp_path / "rules.jsonl"
    loaded, _ = load_suite(suite, expected_sha256=_write_suite(suite, cases))
    report = summarize_results(loaded, {
        "copy": "Ab 1", "unicode": " e\u0301 ", "zh": " 北京。 ", "number": "−２",
    })
    assert report["overall"] == {"correct": 3, "total": 4, "accuracy": 0.75}
    assert report["scoring"]["rules_version"] == 2
    assert report["scoring"]["strict"]["overall"]["correct"] == 0
    assert report["scoring"]["normalized"]["overall"]["correct"] == 3
    assert report["items"][0]["scoring_rule"] == "literal_v2"
    assert not report["items"][0]["normalized_correct"]
    assert score_case(cases[0], "ab 01")["normalized_correct"] is False
    assert score_case(cases[0], "Ab01")["normalized_correct"] is False
    assert score_case(cases[2], "北京。。")["normalized_correct"] is False
    assert score_case(cases[3], "答案是 -2")["normalized_correct"] is False
    assert score_case(cases[3], "2")["normalized_correct"] is False


def test_versioned_scoring_rule_schema_rejects_unknown_and_bad_decimal(tmp_path):
    suite = tmp_path / "rules.jsonl"
    bad = {**_case("bad"), "scoring_rule": "remove_all_spaces_v2"}
    with pytest.raises(ValueError, match="unknown scoring_rule"):
        load_suite(suite, expected_sha256=_write_suite(suite, [bad]))
    bad = {**_case("bad", answer="2 kg"), "scoring_rule": "decimal_literal_v2"}
    with pytest.raises(ValueError, match="invalid decimal_literal_v2 answer"):
        load_suite(suite, expected_sha256=_write_suite(suite, [bad]))


def test_free_generation_accuracy_groups_by_original_question_bytes():
    short = _case("short", answer="答案")
    long = _case("long", answer="答案")
    long["messages"][-1]["content"] = "中" * 100  # 300 UTF-8 bytes, not 100.
    report = summarize_results(
        [short, long], {"short": "答案", "long": " 答案。"},
        prompt_info={"short": {"tokens": 20, "truncated": False},
                     "long": {"tokens": 145, "truncated": False}},
    )
    assert report["by_length"]["0-255"]["total"] == 1
    assert report["by_length"]["256-1023"]["total"] == 1
    assert report["by_length"]["256-1023"]["question_utf8_bytes"] == 300
    assert report["by_length"]["256-1023"]["accuracy"] == 0.0
    assert report["scoring"]["strict"]["by_length"]["0-255"]["accuracy"] == 1.0
    assert report["items"][1]["rendered_prompt_tokens"] == 145
    assert report["items"][1]["truncated"] is False
    with pytest.raises(ValueError, match="Prompt info"):
        summarize_results([short, long], {"short": "答案", "long": "答案"},
                          prompt_info={"short": {"tokens": 20}})
