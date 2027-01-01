import hashlib
import json
from dataclasses import asdict

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eval.fixed_scoring import (
    check_unseen_exact_overlap,
    case_groups,
    collect_generation,
    compare_reports,
    fingerprint_protocol,
    load_suite,
    scan_unseen_train_hashes,
    score_completion,
    score_case,
    sha256_file,
    summarize_results,
    validate_split_audit,
)
from nanochat.assistant_response import ToolEvent
from nanochat.engine import GenerationStep


def _case(case_id, *, domain="zh", slice_name="fixed", metric="exact", answer="答案",
          source_hashes=None):
    return {
        "id": case_id, "domain": domain, "slice": slice_name, "metric": metric,
        "messages": [{"role": "system", "content": "简短回答"},
                     {"role": "user", "content": f"请回答问题 {case_id}。"}],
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


def test_suite_rejects_repeated_prompts_and_nonfinite_answers(tmp_path):
    first, duplicate = _case("one"), _case("two")
    first["messages"][-1]["content"] = "café\r\n你好"
    duplicate["messages"][-1]["content"] = "cafe\u0301\n你好"
    path = tmp_path / "suite.jsonl"
    digest = _write_suite(path, [first, duplicate])
    with pytest.raises(ValueError, match="duplicate prompt"):
        load_suite(path, expected_sha256=digest)
    digest = _write_suite(path, [_case("invalid", metric="numeric_last", answer="Infinity")])
    with pytest.raises(ValueError, match="invalid numeric answer"):
        load_suite(path, expected_sha256=digest)
    with pytest.raises(ValueError, match="duplicate case IDs"):
        summarize_results([first, first], {"one": "答案"})


def test_train_hash_inputs_and_protocol_identity(tmp_path):
    digest = hashlib.sha256(b"document").hexdigest()
    hash_file = tmp_path / "train.sha256"
    hash_file.write_text(digest + "\n", encoding="utf-8")
    train = tmp_path / "converted" / "train"
    train.mkdir(parents=True)
    pq.write_table(pa.table({"raw_sha256": [digest], "normalized_sha256": [digest]}),
                   train / "part.parquet")
    unseen_hash = hashlib.sha256(b"held-out document").hexdigest()
    cases = [_case("held-out", slice_name="unseen", source_hashes=[unseen_hash])]
    scanned = scan_unseen_train_hashes(
        cases, hash_file=hash_file, dataset_dirs=[train.parent],
    )
    assert scanned["exact_overlap_checked"] is True
    assert scanned["unseen_cases_checked"] == 1
    assert scanned["train_hash_count"] is None
    assert scanned["train_hash_values_scanned"] == 3
    assert len(scanned["train_hash_stream_sha256"]) == 64
    hash_file.write_text(unseen_hash + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exact train-source hash overlap"):
        scan_unseen_train_hashes(cases, hash_file=hash_file, dataset_dirs=[train.parent])

    arguments = {"suite_sha256": digest, "tokenizer_sha256": "tokenizer",
                 "checkpoint_id": "model-a", "settings": {"max_new_tokens": 8}}
    first = fingerprint_protocol(**arguments)
    second = fingerprint_protocol(**{**arguments, "checkpoint_id": "model-b"})
    assert first["protocol_sha256"] == second["protocol_sha256"]
    assert first["run_sha256"] != second["run_sha256"]


def test_train_hash_scan_rejects_null_hashes_in_declared_columns(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    shared = "held-out source"
    shared_hash = hashlib.sha256(shared.encode()).hexdigest()
    other_hash = hashlib.sha256(b"different source").hexdigest()
    cases = [_case("held-out", slice_name="unseen", source_hashes=[shared_hash])]
    shard = train / "part.parquet"
    pq.write_table(pa.table({"normalized_sha256": [other_hash]}), shard)
    assert scan_unseen_train_hashes(cases, dataset_dirs=[tmp_path])["train_hash_values_scanned"] == 1
    pq.write_table(pa.table({"text": [shared, "different source"],
                             "raw_sha256": [None, other_hash],
                             "normalized_sha256": [None, other_hash]}), shard)
    with pytest.raises(ValueError, match="Missing source hash.*part.parquet.*raw_sha256"):
        scan_unseen_train_hashes(cases, dataset_dirs=[tmp_path])


def test_fixed_eval_cli_pins_assistant_projection_in_protocol(tmp_path, monkeypatch):
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer
    from eval import fixed_eval

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    tokenizer = RustBPETokenizer.train_from_iterator(iter(["Hi A\n"] * 4), vocab_size=265)
    config = GPTConfig(sequence_len=64, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
                       n_head=1, n_kv_head=1, n_embd=32, window_pattern="L", compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    save_checkpoint(tmp_path / "base_checkpoints" / "projection", 1, model.state_dict(), None,
                    {"model_config": asdict(config)}, tokenizer=tokenizer)
    suite = tmp_path / "suite.jsonl"
    digest = _write_suite(suite, [_case("copy")])
    args = ["--source", "base", "--model-tag", "projection", "--step", "1",
            "--device-type", "cpu", "--attention-backend", "sdpa", "--tools", "calculator",
            "--suite", str(suite), "--suite-sha256", digest, "--max-new-tokens", "2"]
    output = tmp_path / "current.json"
    assert fixed_eval.main([*args, "--output", str(output)]) == 0
    current = json.loads(output.read_text(encoding="utf-8"))
    protocol = current["protocol"]
    assert current["scoring"]["rules_version"] == protocol["settings"]["scoring"]["rules_version"] == 4
    assert protocol["settings"]["scoring"]["answer_projection"] == "assistant_text"
    assert "raw_completion" in current["items"][0]["generation"]
    fields = {key: protocol[key] for key in ("suite_sha256", "tokenizer_sha256", "checkpoint_id")}
    assert fingerprint_protocol(**fields, settings=protocol["settings"]) == protocol

    current["scoring"]["rules_version"] = 2
    protocol["settings"]["scoring"]["rules_version"] = 2
    del protocol["settings"]["scoring"]["answer_projection"]
    current["protocol"] = fingerprint_protocol(**fields, settings=protocol["settings"])
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(current), encoding="utf-8")
    rejected = tmp_path / "rejected.json"
    with pytest.raises(ValueError, match="same pinned evaluation protocol"):
        fixed_eval.main([*args, "--output", str(rejected), "--compare-with", str(legacy)])
    assert not rejected.exists()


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
    assert report["scoring"]["rules_version"] == 4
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


@pytest.mark.parametrize("status", ["success", "budget_exceeded"])
def test_generation_scores_only_assistant_text_with_tool_provenance(status):
    class Tokenizer:
        def encode_special(self, value):
            return {"<|python_start|>": 10, "<|python_end|>": 11,
                    "<|output_start|>": 12, "<|output_end|>": 13}[value]

        def decode(self, tokens):
            return "".join(chr(value) for value in tokens if value >= 32)

    class Engine:
        def generate_steps(self, prompt, **kwargs):
            assert kwargs["enable_tools"] is True
            tokens = [(10, 1, None), (ord("1"), 1, None), (11, 1, None)]
            if status == "success":
                tokens.extend([(12, 0, None), (ord("9"), 0, None), (13, 0, None)])
            end_of_tool = len(tokens) - 1
            tokens.append((99, 1, "eos"))
            for index, (token, sampled, reason) in enumerate(tokens):
                events = ()
                if index == end_of_tool:
                    if status == "success":
                        events = (ToolEvent(0, index, status, True, (ord("1"),), (ord("9"),)),)
                    else:
                        events = (ToolEvent(0, index, status, False, (ord("1"),),
                                            reason="result_does_not_fit"),)
                yield GenerationStep([token], [sampled], [True], [reason is None],
                                     [reason], [index + 1], events)

    success = status == "success"
    result = collect_generation(Engine(), [1], Tokenizer(), max_tokens=8 if success else 4,
                                enable_tools=True)
    assert result["raw_completion"] == ("19" if success else "1")
    assert result["finish_reason"] == "eos"
    assert result["completion"] == result["assistant_content"] == ""
    assert result["generated_tokens"] == (7 if success else 4)
    assert result["visible_output_tokens"] == 0
    assert result["tool_tokens"] == (3 if success else 0)
    assert result["tool_call_count"] == 1
    assert result["tool_success_count"] == int(success)
    assert result["tool_failure_count"] == result["tool_budget_exceeded_count"] == int(not success)
    assert result["terminal_token_id"] == 99
    assert result["history_token_ids"] == ([10, 49, 11, 12, 57, 13] if success else [10, 49, 11])
    assert result["token_provenance"][-1]["terminal"] is True
    case = _case("number", metric="numeric_last", answer="9" if success else "1")
    report = summarize_results([case], {"number": result["completion"]},
                               generation_info={"number": result})
    assert report["overall"] == {"correct": 0, "total": 1, "accuracy": 0.0}
    assert report["items"][0]["generation"]["empty_answer"] is True
    assert report["items"][0]["generation"]["degraded"] is True


def test_unfinished_tool_call_is_counted_as_failure():
    class Tokenizer:
        def encode_special(self, token):
            return {"<|python_start|>": 10, "<|python_end|>": 11, "<|output_start|>": 12}[token]

        def decode(self, ids):
            return "partial"

    class Engine:
        def generate_steps(self, prompt, **kwargs):
            event = ToolEvent(0, 0, "incomplete", False, (), reason="generation_ended_inside_call")
            yield GenerationStep([10], [1], [True], [False], ["length"], [1], (event,))

    result = collect_generation(Engine(), [1], Tokenizer(), max_tokens=1, enable_tools=True)
    assert (result["tool_call_count"], result["tool_failure_count"], result["tool_incomplete_count"]) == (1, 1, 1)


def test_forced_output_start_does_not_count_as_tool_success():
    class Tokenizer:
        def encode_special(self, token):
            return {"<|python_start|>": 10, "<|python_end|>": 11}[token]

        def decode(self, tokens):
            return "".join(chr(value) for value in tokens if value >= 65)

    class Engine:
        def generate_steps(self, prompt, **kwargs):
            for index, token in enumerate([10, 65, 11, 12]):
                final = index == 3
                event = ToolEvent(0, index, "incomplete", False, (65,), reason="result_not_fully_injected")
                yield GenerationStep([token], [0 if final else 1], [True], [not final],
                                     ["length" if final else None], [index + 1], (event,) if final else ())

    result = collect_generation(Engine(), [1], Tokenizer(), max_tokens=4, enable_tools=True)
    assert result["completion"] == ""
    assert result["raw_completion"] == "A"
    assert result["tool_success_count"] == 0
    assert result["tool_failure_count"] == result["tool_incomplete_count"] == 1
    assert result["tool_events"][0]["reason"] == "result_not_fully_injected"


def test_generation_diagnostics_keep_failed_answer_in_denominator():
    case = {**_case("one"), "regression_thresholds": {"min_visible_tokens": 2}}
    generation = {"completion": "", "finish_reason": "bos", "generated_tokens": 1,
                  "visible_output_tokens": 0, "sampled_tokens": 1, "tool_tokens": 0,
                  "tool_call_count": 0, "tool_success_count": 0, "tool_failure_count": 0,
                  "repeated_3gram_ratio": 0.0, "replacement_character_count": 0,
                  "token_provenance": []}
    report = summarize_results([case], {"one": ""}, generation_info={"one": generation})
    assert report["overall"] == {"correct": 0, "total": 1, "accuracy": 0.0}
    assert report["generation"]["overall"]["finish_bos"] == 1
    assert report["generation"]["overall"]["degraded"] == 1
    assert report["generation"]["coverage"] == {"completed": 1, "expected": 1}


def test_split_audit_binds_manifest_and_requires_pass(tmp_path):
    dataset = tmp_path / "data"
    dataset.mkdir()
    manifest = dataset / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    candidate_path = dataset / "near_duplicate_review.jsonl"
    candidate_path.write_text('{"first_sample_id":"a","second_sample_id":"b"}\n', encoding="utf-8")
    near_path = dataset / "near_duplicate_report.json"
    near = {"source_manifest_sha256": sha256_file(manifest),
            "method": "character-5gram-jaccard-prefix-full-scan-v2",
            "threshold": 0.85, "review_file": candidate_path.name,
            "review_candidates_sha256": sha256_file(candidate_path)}
    near_path.write_text(json.dumps(near), encoding="utf-8")
    review_path = tmp_path / "human_review.jsonl"
    review_path.write_text('{"first_sample_id":"a","second_sample_id":"b","decision":"distinct"}\n',
                           encoding="utf-8")
    report_path = tmp_path / "audit.json"
    audit = {"schema_version": 1, "source_manifest_sha256": sha256_file(manifest),
             "status": "pass", "passed": True, "group_audit_available": False,
             "near_scope_complete": True, "near_method": near["method"],
             "near_threshold": near["threshold"],
             "near_report_sha256": sha256_file(near_path),
             "near_cross_split_candidates": 1,
             "review_file": str(review_path.resolve()),
             "review_sha256": sha256_file(review_path)}
    report_path.write_text(json.dumps(audit), encoding="utf-8")
    assert validate_split_audit(dataset, report_path)["group_audit_available"] is False
    legacy = "character-5gram-jaccard-prefix-full-scan-v1"
    near_path.write_text(json.dumps({**near, "method": legacy}), encoding="utf-8")
    report_path.write_text(json.dumps({**audit, "near_method": legacy,
                                        "near_report_sha256": sha256_file(near_path)}), encoding="utf-8")
    with pytest.raises(ValueError, match="near-duplicate method"):
        validate_split_audit(dataset, report_path)
    near_path.write_text(json.dumps(near), encoding="utf-8")
    report_path.write_text(json.dumps(audit), encoding="utf-8")
    review_path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="human review"):
        validate_split_audit(dataset, report_path)
    review_path.write_text('{"first_sample_id":"a","second_sample_id":"b","decision":"distinct"}\n',
                           encoding="utf-8")
    candidate_path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="candidates"):
        validate_split_audit(dataset, report_path)
    candidate_path.write_text('{"first_sample_id":"a","second_sample_id":"b"}\n', encoding="utf-8")
    near_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="near-duplicate report"):
        validate_split_audit(dataset, report_path)
    near_path.write_text(json.dumps(near), encoding="utf-8")
    manifest.write_text("{ }", encoding="utf-8")
    with pytest.raises(ValueError, match="not bound"):
        validate_split_audit(dataset, report_path)


def test_behavior_and_retained_capability_are_audited_independently():
    cases = [{**_case("a"), "capability_group": "retained", "expected_behavior": "answer",
              "refusal_prefixes": ["抱歉"]}, {**_case("b"), "capability_group": "new"}]
    before = summarize_results(cases, {"a": "答案", "b": "错"})
    after = summarize_results(cases, {"a": "抱歉，无法回答", "b": "答案"})
    assert after["behavior"]["by_expected"]["answer"]["refusal_prefix_matches_rate"] == 1
    assert after["behavior"]["unlabeled"] == 1
    for report in (before, after):
        report["protocol"] = {"protocol_sha256": "a" * 64}
    compared = compare_reports(before, after, max_accuracy_drop=0.1, bootstrap_repeats=10)
    assert compared["accuracy_delta"] == 0
    assert compared["by_capability"]["retained"]["accuracy_delta"] == -1
    assert not compared["observed_threshold_passed"]


def test_pairwise_comparison_aligns_ids_and_clusters_families():
    cases = [{**_case("a"), "family_id": "name"},
             {**_case("b"), "family_id": "name"},
             {**_case("c", domain="math"), "family_id": "math"}]
    protocol = fingerprint_protocol(suite_sha256="0" * 64, tokenizer_sha256="tokenizer",
                                    checkpoint_id="one", settings={"seed": 42})
    before = summarize_results(cases, {"a": "答案", "b": "答案", "c": "错"})
    before["protocol"] = protocol
    after = summarize_results(cases, {"a": "错", "b": "答案", "c": "答案"})
    after["protocol"] = fingerprint_protocol(suite_sha256="0" * 64,
                                               tokenizer_sha256="tokenizer",
                                               checkpoint_id="two", settings={"seed": 42})
    comparison = compare_reports(before, after, bootstrap_repeats=100)
    assert comparison["old_right_new_wrong_ids"] == ["a"]
    assert comparison["old_wrong_new_right_ids"] == ["c"]
    assert comparison["accuracy_delta"] == 0.0
    assert comparison["family_clusters"] == 2
    assert comparison["family_ids_complete"] is True
    assert comparison["cluster_bootstrap_95pct_delta"] is not None
    after["protocol"]["protocol_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="same pinned"):
        compare_reports(before, after)


def test_episode_gold_history_is_validated_and_grouped(tmp_path):
    first = {**_case("name-0", answer="记住了。"), "family_id": "name",
             "episode_id": "name-chat", "turn_index": 0}
    second = {**_case("name-1", answer="小雨"), "family_id": "name",
              "episode_id": "name-chat", "turn_index": 1}
    second["messages"] = [*first["messages"],
                          {"role": "assistant", "content": first["answer"]},
                          {"role": "user", "content": "我叫什么？只写名字。"}]
    suite = tmp_path / "episode.jsonl"
    cases, _ = load_suite(suite, expected_sha256=_write_suite(suite, [second, first]))
    groups = case_groups(cases, self_history=True)
    assert [[case["id"] for case in group] for group in groups] == [["name-0", "name-1"]]
    assert len(case_groups(cases, self_history=False)) == 2
    second["messages"][2]["content"] = "错误的历史"
    with pytest.raises(ValueError, match="gold history"):
        load_suite(suite, expected_sha256=_write_suite(suite, [first, second]))


def test_stage_development_gate(tmp_path, monkeypatch):
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import RustBPETokenizer
    from scripts import stage_pipeline
    from eval import fixed_eval
    from types import SimpleNamespace

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    tokenizer = RustBPETokenizer.train_from_iterator(iter(["Hi A\n"] * 4), vocab_size=265)
    config = GPTConfig(sequence_len=128, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
                       n_head=1, n_kv_head=1, n_embd=32, window_pattern="L", compute_dtype="float32")
    model = GPT(config)
    model.init_weights()
    path = tmp_path / "stage"
    for step in (1, 2):
        save_checkpoint(path, step, model.state_dict(), None, {"model_config": asdict(config)}, tokenizer=tokenizer)
    suite = tmp_path / "dev.jsonl"
    gate = dict(suite=str(suite), sha256=_write_suite(suite, [_case("probe", answer="impossible")]),
                min_accuracy=1., max_drop=0., max_new_tokens=2)
    def call(cmd, check):
        assert check and fixed_eval.main(cmd[3:]) == 0
    monkeypatch.setattr(stage_pipeline, "subprocess", SimpleNamespace(run=call))
    def identity(step):
        return json.loads((path / f"meta_{step:06d}.json").read_text())["checkpoint_id"]
    baseline = stage_pipeline.evaluate_dev(gate, path, 1, identity(1), tmp_path)
    with pytest.raises(ValueError, match="Development regression"):
        stage_pipeline.evaluate_dev(gate, path, 2, identity(2), tmp_path, baseline)
