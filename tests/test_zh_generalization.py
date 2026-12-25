"""Contracts for paired Chinese reasoning curricula and the evidence-only baseline."""

import json
import re

import pytest

from data.zh_skills.curriculum import REASONING_ORDERS, SPLITS, generate_group
from data.zh_skills.publish import encode, publish, source, training_rows
from eval.zh_scoring import load_rows, score_turn, summarize
from nanochat.reasoning.zh_verification import public_check
from scripts import zh_evidence_probe


def _case(row):
    return tuple(m["content"] for m in row["messages"])


def _facts(prompt):
    return dict(re.findall(r"^\[([A-Z])\] (.+)$", prompt, re.MULTILINE))


def _score(row, completion=None):
    answer = _case(row)[1]
    generation = dict(completion=answer if completion is None else completion, finish_reason="eos")
    return dict(**row, repeated_3gram_ratio=0.) | score_turn(row, answer, generation)


@pytest.mark.parametrize("split", SPLITS)
def test_three_orders_preserve_scenes_and_do_not_leak_fields(split):
    for index in range(20):
        groups = [generate_group("reasoning", split, index, generalization=True, reasoning_order=order,
                                 min_value=10**9 - 1, max_value=10**9) for order in REASONING_ORDERS]
        for a, b, c in zip(*groups, strict=True):
            assert a["group_id"] == b["group_id"] == c["group_id"]
            assert len({a["id"], b["id"], c["id"]}) == 3
            (q1, r1), (q2, r2), (q3, r3) = map(_case, (a, b, c))
            assert _facts(q1) == _facts(q2) == _facts(q3)
            assert not any(field in q1 for field in ("answer", "steps", "evidence", "JSON"))
            assert json.loads(r2) == json.loads(r3)
            assert r1 == json.loads(r2)["answer"]
            assert list(json.loads(r2)) == ["answer", "steps", "evidence"]
            assert list(json.loads(r3)) == ["evidence", "steps", "answer"]
            assert all(_score(row)["correct"] for row in (a, b, c))
            assert public_check(q2)(r2).status == public_check(q3)(r3).status == "passed"
            assert public_check(q3)(r2).status == "failed"
            wrong_order = _score(c, r2)
            assert not wrong_order["correct"] and not wrong_order["order_correct"]
            assert wrong_order["answer_correct"] and wrong_order["steps_correct"] and wrong_order["evidence_correct"]


@pytest.mark.parametrize("order", REASONING_ORDERS)
def test_contrast_scores_require_both_predictions_and_complete_groups(order):
    rows = generate_group("reasoning", "ood", 7, generalization=True, reasoning_order=order)
    base, swapped, neutral, absent = rows[-4:]
    assert _case(base)[1] == _case(neutral)[1] != _case(swapped)[1]
    original = _facts(_case(base)[0])
    for row, count in ((swapped, 2), (neutral, 1), (absent, 1)):
        facts = _facts(_case(row)[0])
        assert facts.keys() == original.keys()
        assert sum(facts[k] != original[k] for k in facts) == count
    results = [_score(row) for row in rows]
    assert summarize(results)["record_contrasts"]["all_correct"] == {"n": 1, "rate": 1.}
    results[-3] = _score(swapped, _case(base)[1])
    metrics = summarize(results)["record_contrasts"]
    assert metrics["relevant_change"]["rate"] == metrics["all_correct"]["rate"] == 0
    assert metrics["irrelevant_change"]["rate"] == metrics["missing_evidence"]["rate"] == 1
    with pytest.raises(ValueError, match="contrast"):
        summarize(results[:-1])


def test_public_check_binds_day_place_item_and_person_before_accepting_abstention():
    rows = generate_group("reasoning", "dev", 0, generalization=True)
    for row in rows:
        prompt, target = _case(row)
        pred = json.loads(target)
        facts = _facts(prompt)
        assert len(facts) > len(pred["evidence"])
        pred["evidence"] = sorted(facts)
        assert public_check(prompt)(json.dumps(pred)).status == "failed"
    prompt, target = _case(rows[-1])
    assert json.loads(target) == dict(answer="资料不足", evidence=[], steps=[])
    record = next(iter(_facts(prompt).values()))
    assert public_check(prompt.replace(record, "这条记录无法读取。"))(target).status == "uncertain"
    assert public_check(_case(rows[-4])[0])(target).status == "failed"


def test_probe_agrees_on_generator_and_frozen_data_and_rejects_tampering(tmp_path, capsys):
    cfg = dict(seed=42, tasks=["reasoning"], groups=dict.fromkeys(SPLITS, 12),
               generator=dict(generalization=True, reasoning_order="evidence_first"))
    path, root = tmp_path / "config.json", tmp_path / "course"
    path.write_bytes(encode(dict(data=cfg)))
    manifest = publish(cfg, root)
    assert manifest["generator_revisions"] == {"reasoning": "zh-reason-v3"}
    assert all(not {"evidence", "reasoning_order"} & row.keys() for row in training_rows(source(root), "train"))
    assert len(load_rows(root / "dev.jsonl", manifest["files"]["dev.jsonl"])) == 12 * 7
    zh_evidence_probe.main(["--config", str(path)])
    generated = json.loads(capsys.readouterr().out)["splits"]
    zh_evidence_probe.main(["--data", str(root)])
    assert generated == json.loads(capsys.readouterr().out)["splits"]
    for split in SPLITS:
        stats = generated[split]
        assert stats["with_distractors"] == stats["cases"] == 12 * 7
        assert stats["keyword_support"] and stats["keyword_decoy"]
        assert max(stats["original_rate"], stats["paraphrased_rate"]) < .1
    with (root / "dev.jsonl").open("ab") as out:
        out.write(b"\n")
    with pytest.raises(ValueError, match="Changed dataset"):
        zh_evidence_probe.main(["--data", str(root)])


def test_expanded_concept_instances_are_partitioned():
    owners = {}
    for split in SPLITS:
        items = set()
        for index in range(128):
            direct, hierarchy, _, _, inverse = generate_group("concept", split, index, generalization=True)
            item = re.search("从(.+?)出发", _case(hierarchy)[0])[1]
            assert item in _case(direct)[0] and item == _case(inverse)[1]
            assert owners.setdefault(item, split) == split
            items.add(item)
        assert len(items) > 5


@pytest.mark.parametrize("options", [{"generalization": 1}, {"reasoning_order": None},
                                      {"reasoning_order": "unrecognized"}])
def test_invalid_generation_modes_fail_closed(options):
    with pytest.raises(ValueError):
        generate_group("reasoning", "train", 0, **options)
