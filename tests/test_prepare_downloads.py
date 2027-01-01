import json
from collections import defaultdict
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.training_routes.admission import SplitGuard, questions, reward_question_key
from scripts.prepare_downloads import (
    PINS, SIZES, _jsonl, _tiny, adapt, build_rollout_candidates, verify_prepared_rlaif,
)


def pair(answer, question="同一个问题"):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def test_dpo_requires_unchanged_prompt_and_distinct_replies():
    good = {"chosen": pair("A"), "rejected": pair("B")}
    assert adapt(good, "dpo") == ("preference", {"prompt": pair("A")[:1], "chosen": "A", "rejected": "B"})
    for bad, reason in [(pair("B", "另一个问题"), "different_prompt"), (pair(" A "), "equal_reply"),
                        (pair("B")[:-1], "unsupported_pair")]:
        assert adapt(dict(good, rejected=bad), "dpo") == (reason, None)


def test_no_lossy_conversion_and_no_original_modification(tmp_path):
    rows = [dict(conversations=pair("a")), dict(conversations=pair("b") + pair("c")),
            dict(conversations=pair("d")), dict(conversations=pair("e"))]
    rows[2]["conversations"][1]["reasoning_content"] = "reason"
    rows[3]["conversations"][1]["tool_calls"] = []
    source = tmp_path / "sft_t2t_mini.jsonl"
    data = "".join(json.dumps(row) + "\n" for row in rows)
    source.write_text(data)
    counts = _jsonl(source, tmp_path)
    assert counts == {"single_turn": 1, "multi_turn": 1, "reasoning": 1, "tools": 1}
    assert source.read_text() == data
    assert json.loads((tmp_path / "sft_multi_turn.jsonl").read_text()) == {
        "messages": rows[1]["conversations"], "source_line": 2}
    assert [json.loads(s)["source_line"] for s in (tmp_path / "sft_review.jsonl").read_text().splitlines()] == [3, 4]


def test_coig_preserves_context():
    raw = dict(instruction="回答问题", input="  资料", output="答案")
    assert adapt(raw, "coig") == ("instruction", {"messages": pair("答案", "回答问题\n  资料")})
    assert adapt(dict(raw, output=[]), "coig") == ("unsupported_qa", None)
    assert adapt(dict(raw, output=""), "coig") == ("unsupported_qa", None)


def test_minimind_empty_reasoning_placeholder_does_not_hide_plain_turns():
    turns = [dict(m, reasoning_content="") for m in pair("a") + pair("b")]
    assert adapt({"conversations": turns}, "sft") == ("multi_turn", {"messages": pair("a") + pair("b")})
    assert all(m["reasoning_content"] == "" for m in turns)
    for value in (None, " ", "reason"):
        turns[-1]["reasoning_content"] = value
        assert adapt({"conversations": turns}, "sft") == ("reasoning", None)
    turns[-1].update(reasoning_content="", tool_calls=[])
    assert adapt({"conversations": turns}, "sft") == ("tools", None)
    assert adapt({"conversations": [dict(turns[0], content=""), turns[1]]}, "sft") == ("other_schema", None)


def test_mid_subset_and_code_do_not_overlap(tmp_path):
    raw = tmp_path / "input.parquet"
    table = pa.table({"category": ["中文文章", "代码", "中文文章"], "source": ["fw22_4_5", "udcode_l2", "fw22_3_4"],
                      "text": ["文章", "    indented", "另一篇"], "license": ["a", "b", "c"], "quality": [1, 2, 3]})
    pq.write_table(table, raw)
    assert _tiny(raw, tmp_path) == {"中文文章": 2, "代码": 1}
    assert pq.read_table(tmp_path / "zh_education.parquet").equals(table.take([0, 2]))
    assert pq.read_table(tmp_path / "code.parquet").equals(table.take([1]))
    pq.write_table(table.set_column(1, "source", pa.array(["bad", "udcode_l2", "fw22_3_4"])), raw)
    with pytest.raises(ValueError, match="education source"):
        _tiny(raw, tmp_path)


def test_rlaif_removes_only_the_literal_terminal_placeholder():
    history = ([dict(role="system", content="Original instruction")]
               + pair("Keep this reply", "First question") + pair("", "Next question")[:1])
    row = {"conversations": [*history, {"role": "assistant", "content": ""}]}
    assert adapt(row, "rlaif") == ("rlaif", {"protocol": "minimind-rlaif-candidate-v1", "messages": history})
    assert len(row["conversations"]) == len(history) + 1
    for tail in (dict(role="assistant", content="not a placeholder"), dict(role="assistant", content=" "),
                 dict(role="user", content=""), dict(role="assistant", content="", tool_calls=[])):
        assert adapt({"conversations": [*history, tail]}, "rlaif") == ("invalid_rollout_placeholder", None)
    for prompt in (pair("labeled answer"), [dict(role="user", content="")],
                   [dict(role="user", content="bad\ud800unicode")]):
        assert adapt({"conversations": [*prompt, row["conversations"][-1]]}, "rlaif")[1] is None


def _pin_rlaif(source, rows, monkeypatch):
    data = "".join(json.dumps({"conversations": row}) + "\n" for row in rows).encode()
    digest = sha256(data).hexdigest()
    source.write_bytes(data)
    monkeypatch.setitem(PINS, source.name, digest)
    monkeypatch.setitem(SIZES, source.name, len(data))
    return digest


def test_pinned_rlaif_splits_group_related_questions_and_reject_forged_receipts(tmp_path, monkeypatch):
    source = tmp_path / "rlaif.jsonl"
    rows = [pair("", f"Unique question {i}?") for i in range(40)]
    rows += [pair("Previous reply", "Shared first question") + pair("", "Bridge question"),
             pair("Previous reply", "Bridge question") + pair("", "Follow-up question"),
             pair("Previous reply", "Follow-up question") + pair("", "Different follow-up"),
             pair("unexpected assistant text", "Bad placeholder")]
    digest = _pin_rlaif(source, rows, monkeypatch)
    out = tmp_path / "views"
    report = build_rollout_candidates(source, out)
    assert report == verify_prepared_rlaif(out, digest)
    assert report["counts"] == {"rlaif": 43, "invalid_rollout_placeholder": 1}
    assert report["split"]["largest_group"] == 3 and report["split"]["dev_rows"] == 2
    assert report["training_ready"] is False
    other = tmp_path / "rebuild"
    assert build_rollout_candidates(source, other) == report

    guard = SplitGuard("dpo", reward=True, session_isolation=True)
    ownership = defaultdict(set)
    for split in ("dev", "train"):
        path = out / f"rlaif_{split}_prompts.jsonl"
        for raw in path.read_bytes().splitlines():
            row = json.loads(raw)
            assert row["split"] == split and row["prompt"][-1]["role"] == "user"
            guard.check(row, split == "dev")
            for key in questions(row["prompt"], key=reward_question_key):
                ownership[key].add(split)
    assert all(len(splits) == 1 for splits in ownership.values())

    dev = out / "rlaif_dev_prompts.jsonl"
    raw = dev.read_bytes()
    dev.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="mismatched"):
        verify_prepared_rlaif(out, digest)
    changed = raw.replace(b'"split":"dev"', b'"split":"train"')
    dev.write_bytes(changed)
    report["outputs"][dev.name] = sha256(changed).hexdigest()
    (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="source row"):
        verify_prepared_rlaif(out, digest)


def test_rlaif_never_publishes_collapsed_splits_or_wrong_source_bytes(tmp_path, monkeypatch):
    source, out = tmp_path / "rlaif.jsonl", tmp_path / "views"
    _pin_rlaif(source, [pair("", "same prompt?"), pair("", "same prompt")], monkeypatch)
    with pytest.raises(ValueError, match="disjoint RLAIF"):
        build_rollout_candidates(source, out)
    assert not out.exists()

    _pin_rlaif(source, [pair("", "question A"), pair("", "question B")], monkeypatch)
    source.write_bytes(source.read_bytes().replace(b"question A", b"question X"))
    with pytest.raises(ValueError, match="Source changed"):
        build_rollout_candidates(source, out)
    assert not out.exists()


def _rlaif_protection_inputs(tmp_path):
    sft = tmp_path / "sft"
    val = sft / "val" / "part.parquet"
    val.parent.mkdir(parents=True)
    messages = pair("reply", "Rendered and expanded question")
    messages[0]["metadata"] = {"original_question": "Keep this original?"}
    observation = pair("finish", "Observation specific text")
    observation[0]["metadata"] = {"observation": True}
    pq.write_table(pa.table({"sample_id": ["held-sft-id"], "messages_json": [json.dumps({
        "task": "tools", "messages": messages + observation,
    })]}), val)
    test = sft / "test" / "part.parquet"
    test.parent.mkdir()
    test.write_text("not a Parquet file", encoding="utf8")
    coverage = sft / "coverage.json"
    coverage.write_text(json.dumps({"files": {
        "val/part.parquet": sha256(val.read_bytes()).hexdigest(),
        "test/part.parquet": "intentionally invalid Test digest",
    }}), encoding="utf8")
    questions = tmp_path / "questions.jsonl"
    questions.write_text('{"question":"external protected"}\n', encoding="utf8")
    return sft, val, questions


def test_rlaif_protection_uses_original_val_questions_and_binds_the_cache(tmp_path, monkeypatch):
    sft, val, questions = _rlaif_protection_inputs(tmp_path)
    source = tmp_path / "rlaif.jsonl"
    rows = [pair("", f"Other {i}") for i in range(24)]
    rows += [pair("", "  KEEP THIS ORIGINAL ?  "), pair("", "external protected"),
             pair("", "Observation specific text")]
    digest = _pin_rlaif(source, rows, monkeypatch)
    bare, out = tmp_path / "bare", tmp_path / "protected"
    build_rollout_candidates(source, bare)
    bound = dict(protect_sft_val=sft, protect_questions=questions)
    report = build_rollout_candidates(source, out, **bound)
    assert verify_prepared_rlaif(out, digest, **bound) == report
    assert report["counts"] == {"rlaif": 25, "protected_prompt": 2}
    assert report["protection"]["excluded_rows"] == 2
    assert set(report["protection"]["sources"]["sft_val"]["files"]) == {"val/part.parquet"}
    exclusion_file = out / "rlaif_excluded.jsonl"
    excluded = [json.loads(line) for line in exclusion_file.read_bytes().splitlines()]
    assert [row["source_line"] for row in excluded] == [25, 26]
    assert [set(row["matches"]) for row in excluded] == [{"sft_val"}, {"questions"}]
    assert b"KEEP THIS ORIGINAL" not in exclusion_file.read_bytes()
    assert b"external protected" not in exclusion_file.read_bytes()
    assert "Observation specific text" in (out / "rlaif_candidates.jsonl").read_text(encoding="utf8")

    with pytest.raises(ValueError, match="protection inputs"):
        verify_prepared_rlaif(out, digest)
    with pytest.raises(ValueError, match="protection inputs"):
        verify_prepared_rlaif(bare, digest, **bound)
    questions.write_text('{"question":"different question"}\n', encoding="utf8")
    with pytest.raises(ValueError, match="protection sources"):
        verify_prepared_rlaif(out, digest, **bound)
    questions.write_text('{"question":"external protected"}\n', encoding="utf8")
    with val.open("ab") as stream:
        stream.write(b"changed VAL")
    with pytest.raises(ValueError, match="SFT Val shard digest"):
        verify_prepared_rlaif(out, digest, **bound)


def test_rlaif_cached_protection_checks_exclusion_contents(tmp_path, monkeypatch):
    source, out = tmp_path / "rlaif.jsonl", tmp_path / "protected"
    digest = _pin_rlaif(source, [pair("", prompt) for prompt in ("first question", "second question", "protected")], monkeypatch)
    questions = tmp_path / "questions.jsonl"
    questions.write_text('{"question":"protected"}\n', encoding="utf8")
    report = build_rollout_candidates(source, out, protect_questions=questions)
    path = out / "rlaif_excluded.jsonl"
    row = json.loads(path.read_bytes())
    row["matches"]["questions"] = ["prompt_key:" + "0" * 64]
    changed = (json.dumps(row) + "\n").encode()
    path.write_bytes(changed)
    report["outputs"][path.name] = sha256(changed).hexdigest()
    (out / "report.json").write_text(json.dumps(report), encoding="utf8")
    with pytest.raises(ValueError, match="exclusion evidence"):
        verify_prepared_rlaif(out, digest, protect_questions=questions)
