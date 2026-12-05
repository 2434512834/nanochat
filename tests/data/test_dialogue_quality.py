import json

import pytest

from data.base.prepare_base_dialogue import prepare as prepare_base
from data.sft.prepare_dialogue_sft import prepare as prepare_sft
from tasks.sft.sft_audit import build_audit_report_from_sources


def dialogue(topic, answer="可以先了解背景，再根据实际情况选择合适的办法。"):
    return {"messages": [
        {"role": "user", "content": topic},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": "接下来应该怎么做？"},
        {"role": "assistant", "content": "请把关键条件记录下来，然后逐项核对。"},
    ]}


def write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
    )


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_quality_audit_reports_cross_split_and_promotion_without_filtering(tmp_path):
    train, val = (tmp_path / f"{split}.jsonl" for split in ("train", "val"))
    common = "周末和家人去新开的图书馆参观，想了解借书证的办理流程以及需要提前准备的材料"
    campaign = "关注公众号并扫码领取资料，详细信息请查看 https://example.com/intro"
    write_rows(train, [
        dialogue(common + "。"),
        *[dialogue(topic, campaign) for topic in ("如何购票？", "要带什么？", "还开放吗？")],
    ])
    write_rows(val, [dialogue(common + "呀")])
    report = build_audit_report_from_sources(
        [(train, "auto")], [(val, "auto")], dialogue_quality=True,
    )
    diagnostics = report["dialogue_quality"]
    assert report["train"]["valid_records"] == 4
    assert report["val"]["valid_records"] == 1
    near = diagnostics["cross_split_near_duplicates"]
    assert near["confirmed_pairs"] >= 1
    assert near["pairs_by_split"] == [{"splits": ["train", "val"], "confirmed_pairs": near["confirmed_pairs"]}]
    assert any(row["locations"]["train"] == f"{train}:1" for row in near["examples"])
    templates = diagnostics["reply_templates"]
    assert templates["promotion_phrase_candidate_count"] == 1
    assert templates["examples"][0]["distinct_contexts"] == 3
    assert templates["examples"][0]["link"]
    assert campaign not in json.dumps(diagnostics, ensure_ascii=False)


@pytest.mark.parametrize("prepare", [prepare_base, prepare_sft])
def test_human_semantic_decisions_preserve_split_assignment(tmp_path, prepare):
    train, val = (tmp_path / f"{split}.jsonl" for split in ("train", "val"))
    write_rows(train, [dialogue("怎样规划图书阅读？"), dialogue("如何挑选旅行用品？")])
    write_rows(val, [dialogue("如何制定跑步计划？")])
    before = tmp_path / "before"
    prepare([train], before, val_inputs=[val], source_format="auto")
    excluded, review = (row["dialogue_id"] for row in read_rows(before / "train.jsonl"))
    judgments = tmp_path / "human.jsonl"
    write_rows(judgments, [
        {"dialogue_id": excluded, "checks": {"relevance": "flag"}},
        {"dialogue_id": review, "checks": {"entity_consistency": "uncertain"}},
    ])
    after = tmp_path / "after"
    report = prepare(
        [train], after, val_inputs=[val], source_format="auto", human_semantic_audit=judgments,
    )
    assert report["counts"]["human_semantic_flag"] == 1
    assert report["human_semantic_audit"]["judgments"] == 2
    assert [row["dialogue_id"] for row in read_rows(after / "train.jsonl")] == [review]
    assert read_rows(after / "val.jsonl") == read_rows(before / "val.jsonl")
    assert read_rows(after / "review.jsonl")[0]["dialogue_id"] == review
    assert read_rows(after / "rejected.jsonl")[0]["dialogue_id"] == excluded
    assert (after / "dialogue_quality_report.json").is_file()

    write_rows(judgments, [{"dialogue_id": "missing", "checks": {"relevance": "flag"}}])
    unpublished = tmp_path / "unpublished"
    with pytest.raises(ValueError, match="unmatched dialogue IDs"):
        prepare(
            [train], unpublished, val_inputs=[val], source_format="auto",
            human_semantic_audit=judgments,
        )
    assert not unpublished.exists()
