import json

import pytest

from data.sft.audit_dialogue_corpus import Source
from data.sft.dialogue_adjudication import DECISION_SCHEMA, apply_review, export_review
from data.sft.dialogue_release import rebuild
from tasks.local_sft import LocalSFT


def dialogue(question, answer):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")


@pytest.fixture
def review_case(tmp_path):
    overlapping = dialogue("你喜欢什么颜色？", "我喜欢蓝色。")
    followup = dialogue("你喜欢什么水果？", "我喜欢苹果。")
    raw = {
        "train": [dialogue("今天去哪里？", "今天去公园。")],
        "val": [{"messages": overlapping["messages"] + followup["messages"]},
                dialogue("桌上有什么水果？", "桌上有香蕉。"),
                dialogue("明天去哪里？", "明天去学校。")],
        "test": [overlapping, dialogue("桌上有什么水果？", "桌上有梨。")],
    }
    sources = []
    for split, rows in raw.items():
        path = tmp_path / f"{split}.jsonl"
        write_rows(path, rows)
        sources.append(Source("fixture", split, path))
    candidate, review = tmp_path / "candidate", tmp_path / "review"
    rebuild(sources, candidate)
    assert export_review(candidate, review)["cases"] == 2
    cases = [json.loads(line) for line in (review / "review.jsonl").read_text(encoding="utf8").splitlines()]
    private = {row["case_id"]: row for row in map(json.loads,
        (review / "private_index.jsonl").read_text(encoding="utf8").splitlines())}
    approvals = []
    for case in cases:
        assert "members" not in case and "split" not in case
        common = {"schema": DECISION_SCHEMA, "case_id": case["case_id"],
                  "candidate_manifest_sha256": case["candidate_manifest_sha256"],
                  "review_status": "approved", "reviewer": "fixture", "reason": "fixture decision"}
        if case["issue_type"] == "partial_overlap":
            approvals.append({**common, "decision": "derive_valid", "derived_record": followup,
                              "recovery_evidence": "Follow-up question is self-contained."})
        else:
            assert len(case["answers"]) == 2
            test = next(m for m in private[case["case_id"]]["members"] if m["record"]["split"] == "test")
            approvals.append({**common, "decision": "keep_test_only", "option_id": test["target"]})
    return candidate, approvals, sources, followup


def test_adjudication_rebuild_preserves_sources_and_rescans(tmp_path, review_case):
    candidate, approvals, sources, followup = review_case
    before = [s.path.read_bytes() for s in sources]
    path = tmp_path / "approved.jsonl"
    write_rows(path, approvals)
    output = tmp_path / "adjudicated"
    result = apply_review(candidate, path, output)
    assert result["gates"]["cross_split_leakage_gate"] == "PASS"
    assert result["gates"]["supervision_conflict_gate"] == "PASS"
    assert result["gates"]["overall_release_gate"] == "BLOCKED"
    assert result["adjudication"]["derived"] == 1 and result["adjudication"]["quarantined"] == 2
    assert followup in LocalSFT(output / "cleaned/val.jsonl").rows
    assert before == [s.path.read_bytes() for s in sources]


@pytest.mark.parametrize("failure", ["stale", "duplicate", "incomplete", "unsupported", "source_changed"])
def test_adjudication_rejects_invalid_or_stale_approvals(tmp_path, review_case, failure):
    candidate, approvals, sources, _ = review_case
    if failure == "stale":
        approvals[0]["candidate_manifest_sha256"] = "stale"
    elif failure == "duplicate":
        approvals.append(approvals[0])
    elif failure == "incomplete":
        approvals.pop()
    elif failure == "unsupported":
        approvals[0]["decision"] = "allow_multiple_answers"
    else:
        with sources[0].path.open("a", encoding="utf8") as handle:
            handle.write("\n")
    path = tmp_path / "approved.jsonl"
    write_rows(path, approvals)
    output = tmp_path / "adjudicated"
    with pytest.raises(ValueError):
        apply_review(candidate, path, output)
    assert not output.exists()
