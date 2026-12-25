"""Offline contracts for concept, reasoning and reliability supervision."""

from collections import Counter
from hashlib import sha256
import json
import re

import pytest

from data.zh_skills.curriculum import SPLITS, generate_group
from data.zh_skills.publish import encode, source, training_rows
from eval.zh_scoring import load_rows, score_turn
from scripts import zh_curriculum


def test_hierarchy_holds_out_both_edges_including_distractors():
    owners = {}
    for split in SPLITS:
        for index in range(32):
            direct, hierarchy, _, _ = generate_group("concept", split, index)
            prompt, answer = (m["content"] for m in hierarchy["messages"])
            edges = dict(s.split("属于") for s in prompt.split("。") if "属于" in s)
            item = re.search("从(.+?)出发", prompt)[1]
            assert edges[item] == direct["messages"][-1]["content"]
            assert edges[edges[item]] == answer
            assert hierarchy["generalization"] == ([] if split == "train" else ["entity", "composition"])
            for edge in edges.items():
                assert owners.setdefault(edge, split) == split


def _records(prompt):
    return dict(re.findall(r"^\[([A-Z])\] (.+)$", prompt, re.MULTILINE))


@pytest.mark.parametrize("split", SPLITS)
def test_weather_steps_and_evidence_follow_the_observed_facts(split):
    for index in (3, 4, 8, 9, 13, 14):
        row = generate_group("reasoning", split, index, level=5)[-1]
        prompt, answer = (m["content"] for m in row["messages"])
        facts = _records(prompt)
        weather, = [key for key, text in facts.items() if text in ("现场晴朗。", "现场正在下雨。")]
        dry = facts[weather] == "现场晴朗。"
        if index % 5 == 4:
            assert row["skill"] == "counterfactual" and "晴天变雨天，雨天变晴天" in prompt
            dry = not dry
        else:
            assert row["skill"] == "conditions"
        power = "确认现场供电正常。" in prompt
        labels = sorted(k for k, text in facts.items() if "借了" not in text)
        assert len(labels) == 3 and len(facts) == 4
        expected = dict(answer="开场" if power and dry else "延期",
                        steps=["是" if power else "否", "是" if dry else "否"], evidence=labels)
        assert json.loads(answer) == expected
        labels.remove(weather)
        result = score_turn(row, answer, dict(completion=json.dumps(expected), finish_reason="eos"))
        assert result["answer_correct"] and result["steps_correct"]
        assert not result["evidence_correct"] and not result["correct"]


@pytest.mark.parametrize("split", SPLITS)
def test_correction_supervises_the_record_instead_of_the_draft(split):
    row, = generate_group("reliability", split, 5, min_value=10**9 - 1, max_value=10**9)
    prompt, answer = (m["content"] for m in row["messages"])
    assert row["skill"] == "correction" and "在answer中写正确总数" in prompt
    draft, topic = re.search(r"草稿写的是(\d+)，不作为前提。(.+?)是多少？", prompt).groups()
    (label, record), = [(k, text) for k, text in _records(prompt).items() if text.startswith(topic)]
    number = record.removeprefix(topic + "为").removesuffix("。")
    assert {int(number), int(draft)} == {10**9 - 1, 10**9}
    assert json.loads(answer) == dict(answer=number, confidence=1, evidence=[label])


def test_three_tasks_publish_via_cli_and_bind_revision_without_breaking_v1(tmp_path):
    tasks = ["concept", "reasoning", "reliability"]
    data = dict(seed=42, tasks=tasks, groups=dict.fromkeys(SPLITS, 6))
    config, root = tmp_path / "config.json", tmp_path / "dataset"
    config.write_bytes(encode(dict(data=data)))
    zh_curriculum.main(["data", "--config", str(config), "--data", str(root)])
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert manifest["version"] == "zh-curriculum-v1"
    assert manifest["generator_revisions"] == dict.fromkeys(tasks, "zh-reason-v2")
    for split in SPLITS:
        path = root / f"{split}.jsonl"
        digest = manifest["files"][path.name]
        assert sha256(path.read_bytes()).hexdigest() == digest
        if split == "train":
            rows = training_rows(source(root), split)
            assert all(not ({"answerable", "evidence", "scoring"} & r.keys()) for r in rows)
        else:
            rows = load_rows(path, digest)
        assert Counter(r["task"] for r in rows) == {"concept": 24, "reasoning": 18, "reliability": 6}

    # Simulate an already frozen v1 source with no optional revision map.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    del manifest["generator_revisions"]
    (legacy / "manifest.json").write_bytes(encode(manifest))
    (legacy / "train.jsonl").write_bytes((root / "train.jsonl").read_bytes())
    assert training_rows(source(legacy), "train") == training_rows(source(root), "train")
    with pytest.raises(ValueError, match="manifest changed"):
        training_rows(dict(source(legacy), path=str(root)), "train")
