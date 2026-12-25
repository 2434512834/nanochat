"""Regressions at the published fact and per-answer evidence boundaries."""
from collections import defaultdict
import hashlib
import json
import re

import pytest

from data.capability_tasks import ATOMICS, digest, write_dataset
from data.verifiable_tasks import load_split
from eval import strict, strict_evidence as evidence
from test_strict_evidence import bundle


@pytest.mark.parametrize("seed", [42, 713])
def test_published_memory_questions_resist_slot_and_verb_shortcuts(tmp_path, seed):
    """Probe the actual serialized prompts, independently of capability_audit.decode."""
    root = tmp_path / "facts"
    count = 96
    write_dataset(root, train_count=len(ATOMICS), dev_count=count, test_count=2, seed=seed,
                  diverse_facts=True)
    questions = defaultdict(list)
    for line in (root / "dev-eval.jsonl").read_bytes().splitlines():
        case = json.loads(line)
        if case["domain"] in {"memory_current", "memory_previous", "memory_other"}:
            questions[case["domain"]].append(case)

    assert len(questions) == 3
    for domain, cases in questions.items():
        assert len(cases) == count
        positions, verb_ranks, numeric_ranks = set(), set(), set()
        verb = "登记" if domain == "memory_previous" else "更新"
        for case in cases:
            messages = case["messages"]
            assert messages[-1]["role"] == "user"
            answer = case["answer"]
            assert re.fullmatch(r"[0-9]{10}", answer)
            users = [m["content"] for m in messages if m["role"] == "user"]
            facts = [s for s in users if s.startswith(verb)]
            candidates = [re.search(r"[0-9]{10}", s)[0] for s in facts]
            assert len(set(candidates)) == len(candidates) == 3
            # No earlier assistant reply gives this question away.
            assert all(answer not in m["content"] for m in messages if m["role"] == "assistant")
            positions.add(len(users))
            verb_ranks.add(candidates.index(answer))
            numeric_ranks.add(sorted(candidates).index(answer))
        assert positions == {7, 8, 9}
        assert verb_ranks == numeric_ranks == {0, 1, 2}


@pytest.mark.parametrize("corruption", ["protocol_downgrade", "rehashed_label"])
def test_training_rebuilds_diverse_facts_after_republication(tmp_path, corruption):
    root = tmp_path / "facts"
    manifest = write_dataset(root, train_count=len(ATOMICS), dev_count=2, test_count=2, diverse_facts=True)
    rows = load_split(root, "train", for_training=True)
    if corruption == "protocol_downgrade":
        del manifest["fact_protocol"]
    else:
        row = next(r for r in rows if r["task"] == "grounding_original")
        wrong = next(r["answer"] for r in rows
                     if r["task"] == "grounding_revised" and r["group_id"] == row["group_id"])
        assert wrong != row["answer"]
        row["answer"] = row["messages"][-1]["content"] = wrong
        row["sample_id"] = digest(row["messages"])
        payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()
        (root / "train.jsonl").write_bytes(payload)
        manifest["files"]["train"]["sha256"] = hashlib.sha256(payload).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="rows do not match the recorded capability generator"):
        load_split(root, "train", for_training=True)


@pytest.mark.parametrize("field,value,error", [
    ("split", "final", "binding"),
    ("checkpoint_id", "B", "binding"),
    ("protocol", "different-protocol", "binding"),
    ("selection_id", "from-held-out", "binding"),
    ("metric", "mbpp", "binding"),
    ("scores", {}, "binding"),
    ("sandbox_id", "  ", "isolated evaluator"),
])
def test_raw_receipt_cannot_mix_runs_or_legacy_scores(tmp_path, field, value, error):
    args = bundle(tmp_path, "humaneval")
    path = args[0]
    strict.publish(path, {**strict.read(path), field: value})
    for check_only in (True, False):
        with pytest.raises(ValueError, match=error):
            evidence.collect(*args, validate_only=check_only)


def test_receipt_binds_by_prompt_not_position_or_count(tmp_path):
    args = bundle(tmp_path, "longbench")
    path, ids = args[0], args[6]
    receipt = strict.read(path)
    receipt["items"].reverse()
    receipt["items"][0]["response"] = ""
    strict.publish(path, receipt)
    result = evidence.collect(*args)
    assert result["scores"] == {ids[0]: 2/3, ids[1]: 0}
    assert result["total"] == 2 and result["score"] == 1/3
    receipt["items"][0]["sample_hash"] = "0" * 64
    strict.publish(path, receipt)
    with pytest.raises(ValueError, match="Missing or extra response"):
        evidence.collect(*args)


@pytest.mark.parametrize("changed", ["receipt", "dataset"])
def test_receipt_rechecks_input_bytes_after_regrading(tmp_path, monkeypatch, changed):
    args = bundle(tmp_path, "longbench")
    source = args[0] if changed == "receipt" else args[1]
    regrade = evidence._longbench

    def mutate_once(row, response):
        grade = regrade(row, response)
        if row["key"] == 0:
            # File replacement keeps the original open reader and valid JSON.
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b" " + source.read_bytes())
            replacement.replace(source)
        return grade

    monkeypatch.setattr(evidence, "_longbench", mutate_once)
    with pytest.raises(ValueError, match="inputs changed during scoring"):
        evidence.collect(*args)
