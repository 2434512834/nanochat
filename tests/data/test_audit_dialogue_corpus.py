import json

import pytest

from data.sft import audit_dialogue_corpus
from data.sft.audit_dialogue_corpus import Source, run
from tasks.local_sft import LocalSFT


def test_near_review_reads_raw_lccc_json(tmp_path):
    source = tmp_path / "LCCC-base_test.json"
    source.write_text(
        json.dumps([["今天天气怎么样？", "今天阳光充足。"]], ensure_ascii=False), encoding="utf-8"
    )
    report_dir = tmp_path / "near"

    status = audit_dialogue_corpus.main([
        "near", "--source", "lccc", "test", str(source), "--report-dir", str(report_dir)
    ])

    report = json.loads((report_dir / "near_report.json").read_text(encoding="utf-8"))
    assert status == 1
    assert report["scope"] == "supplied_raw_sources"
    assert report["counters"]["rows"] == 1
    assert report["near_duplicate_gate"] == "BLOCKED"


class Tokenizer:
    semantic_fingerprint = "test-renderer"

    def render_conversation(self, row, max_tokens):
        return [1, 2], [0, 1]


def dialog(user, answer="好", *, reasoning=None):
    target = {"role": "assistant", "content": answer}
    if reasoning is not None:
        target["reasoning_content"] = reasoning
    return {"messages": [{"role": "user", "content": user}, target]}


def make_sources(tmp_path, train, val):
    out = []
    for split, rows in (("train", train), ("val", val)):
        path = tmp_path / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")
        out.append(Source("source", split, path))
    return out


@pytest.mark.parametrize("key", ["raw_dialogue", "upstream_dialogue", "multi_turn_first_prompt",
                                 "conflicting_supervision"])
def test_blockers_publish_evidence_and_keep_output_absent(tmp_path, key):
    left = dialog("训练问题")
    right = dialog("验证问题")
    if key == "raw_dialogue":
        right = left
    elif key == "upstream_dialogue":
        left["dialogue_id"] = right["dialogue_id"] = "origin-1"
    elif key == "multi_turn_first_prompt":
        right = dialog("训练问题", "可以")
        for row in (left, right):
            row["messages"] += dialog("之后怎么办")["messages"]
    else:
        extra = dialog("训练问题", "不行")
    sources = make_sources(tmp_path, [left, extra] if key == "conflicting_supervision" else [left], [right])
    audit = tmp_path / "audit"
    output = tmp_path / "published"
    result = run(sources, audit, output=output, approved_report=tmp_path / "unused", tokenizer=Tokenizer())
    assert result["status"] == "BLOCKED"
    assert key in (audit / "findings.jsonl").read_text(encoding="utf8")
    assert not output.exists()


def test_apply_requires_same_audit_and_preserves_format_options(tmp_path):
    row = dialog("训练问题", reasoning="保留推理")
    other_option = {**row, "sft_options": {"truncation": "error"}}
    incomplete = {"messages": row["messages"] + [{"role": "user", "content": "末轮未回答"}]}
    sources = make_sources(tmp_path, [row, row, other_option, incomplete], [dialog("验证问题")])
    audit = tmp_path / "audit"
    report = run(sources, audit, tokenizer=Tokenizer())
    assert report["status"] == "PASS"
    assert report["counts"]["invalid_conversation"] == 1
    assert len((audit / "removals.jsonl").read_text(encoding="utf8").splitlines()) == 1
    approval = audit / "audit.json"
    output = tmp_path / "published"
    with pytest.raises(ValueError, match="approved audit"):
        run(sources, tmp_path / "wrong", output=output, approved_report=approval,
            tokenizer=Tokenizer(), context=128)
    assert not output.exists()
    assert run(list(reversed(sources)), tmp_path / "apply", output=output,
               approved_report=approval, tokenizer=Tokenizer()) == report
    loaded = LocalSFT(output / "single_turn" / "train.jsonl")
    assert len(loaded) == 2
    assert all(row["messages"][1]["reasoning_content"] == "保留推理" for row in loaded.rows)
    assert {row.get("sft_options", {}).get("truncation", "truncate") for row in loaded.rows} == {"error", "truncate"}
    assert not (output / "multi_turn").exists()


def test_input_change_during_staging_blocks_publication(tmp_path, monkeypatch):
    sources = make_sources(tmp_path, [dialog("训练问题")], [dialog("验证问题")])
    audit_dir = tmp_path / "audit"
    run(sources, audit_dir, tokenizer=Tokenizer())
    select = audit_dialogue_corpus._select

    def select_then_change(db, removals, stage=None):
        result = select(db, removals, stage)
        if stage is not None:
            with sources[0].path.open("a", encoding="utf8") as handle:
                handle.write("\n")
        return result

    monkeypatch.setattr(audit_dialogue_corpus, "_select", select_then_change)
    output = tmp_path / "published"
    apply_dir = tmp_path / "apply"
    result = run(sources, apply_dir, output=output, approved_report=audit_dir / "audit.json",
                 tokenizer=Tokenizer())
    assert result["status"] == "BLOCKED"
    assert result["blockers"] == ["input_changed"]
    assert json.loads((apply_dir / "audit.json").read_text(encoding="utf8")) == result
    assert not output.exists()


def test_dry_run_protects_test_and_reports_conflicts_independently(tmp_path):
    duplicate = dialog("共享问题")
    variant = {**duplicate, "sft_options": {"truncation": "error"}}
    sources = make_sources(tmp_path, [duplicate, variant], [duplicate, dialog("共享问题", "不好")])
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps(duplicate) + "\n", encoding="utf8")
    sources.append(Source("source", "test", test))
    before = [source.path.read_bytes() for source in sources]
    report_dir = tmp_path / "dry-run"
    result = run(sources, report_dir, tokenizer=Tokenizer(), preview_repairs=True)
    assert result["status"] == "BLOCKED"
    assert result["finding_breakdown"]["cross_split"]["supervision"] == 1
    assert result["finding_breakdown"]["conflicting_supervision"]["supervision"] == 1
    proposals = [json.loads(line) for line in (report_dir / "proposed_repairs.jsonl").read_text().splitlines()]
    assert [(p["split"], p["retained_split"]) for p in proposals] == [("train", "test"), ("val", "test")]
    assert proposals[0]["location"].endswith("train.jsonl:1")
    assert result["repair_preview"]["train"]["proposed_removed_effective_tokens"] == 1
    assert result["repair_preview"]["test"]["proposed_removals"] == 0
    assert before == [source.path.read_bytes() for source in sources]
