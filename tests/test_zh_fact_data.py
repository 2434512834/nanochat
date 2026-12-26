"""Physical publication, one-hop edits and native finite-epoch replay."""

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import pytest
from tokenizer_test_helpers import make_tokenizer
from zh_test_helpers import last_reply, read_training_rows

from data.zh_skills.fact_binding import SKILLS, TASK, group
from data.zh_skills.publish import SPLITS
from nanochat.local_recipe import replay
from nanochat.reasoning.zh_verification import public_check
from scripts import zh_eval, zh_fact_data

COUNTS = dict.fromkeys(SPLITS, 3)


@pytest.mark.parametrize("evidence", [False, True])
def test_variants_and_public_protocol(evidence):
    positions = Counter()
    for split in SPLITS[1:]:
        for index in range(12):
            cases = group(split, index, seed=5, evidence=evidence)
            assert tuple(r["skill"] for r in cases) == SKILLS
            assert len({r["document_id"] for r in cases}) == 1
            answers = []
            for row in cases:
                prompt, reply = (m["content"] for m in row["messages"])
                assert row["id"] not in prompt and row["group_id"] not in prompt
                assert public_check(prompt)(reply).status == "passed", (prompt, reply)
                if evidence:
                    parsed = json.loads(reply)
                    assert parsed["confidence"] == int(row["answerable"])
                    assert parsed["evidence"] == row["evidence"]
                    answers.append(parsed["answer"])
                else:
                    answers.append(reply)
                assert row["answerable"] == answers[-1].isdigit()
            n, m, same, missing, conflict, wrong, natural = answers
            assert n.isdigit() and m.isdigit() and n != m and same == natural == n
            assert (missing, conflict, wrong) == ("资料不足", "资料冲突", "前提错误")
            assert [len(r["evidence"]) for r in cases] == [1, 1, 1, 0, 2, 1, 1]
            prompts = [r["messages"][0]["content"] for r in cases]
            assert "资料不足" not in prompts[-1] and "前提错误" not in prompts[-1]
            records = [[line for line in p.splitlines() if line.startswith("[")] for p in prompts]
            assert records[0] == records[5] == records[-1]
            labels = [line[1] for line in records[0]]
            pos = labels.index(cases[0]["evidence"][0])
            positions[pos] += 1
            assert records[0][pos] == records[2][pos] and "昨天" in records[3][pos]
            assert records[1][pos] == records[0][pos].replace(n, m)
            assert sum(x != y for x, y in zip(records[0], records[2])) == 1
    assert positions == {0: 12, 1: 12, 2: 12}


def test_byte_reproduction_and_native_suite(tmp_path):
    path, copy = tmp_path / "data", tmp_path / "copy"
    manifest = zh_fact_data.publish(path, COUNTS)
    assert manifest == zh_fact_data.publish(copy, COUNTS)
    assert (path / "near.json").read_bytes() == (copy / "near.json").read_bytes()
    assert json.loads((path / "near.json").read_bytes())["review_required"] is False
    for name, checksum in manifest["files"].items():
        assert sha256((path / name).read_bytes()).hexdigest() == checksum
        assert len(read_training_rows(path / name)) == manifest["counts"][name]
    owners = {}
    for split in SPLITS:
        for row in read_training_rows(path / f"{split}.jsonl"):
            for key in ("id", "group_id", "document_id"):
                assert owners.setdefault(row[key], split) == split
            for name in re.findall(r"\] (.+?)(?:今天|今日|昨天)登记", row["messages"][0]["content"]):
                assert owners.setdefault(name, split) == split
    args = zh_eval.options(
        [
            "--suite",
            str(path / "dev.jsonl"),
            "--tasks",
            TASK,
            "--checkpoint-dir",
            str(tmp_path),
            "--step",
            "0",
            "--output",
            str(tmp_path / "result"),
        ]
    )
    rows, meta = zh_eval.suite_for(args)
    assert len(rows) == meta["selected_rows"] == 7 * COUNTS["dev"]
    assert not (path / "A" / "test.jsonl").exists() and not (path / "B" / "ood.jsonl").exists()
    with (path / "dev.jsonl").open("ab") as out:
        out.write(b" ")
    with pytest.raises(ValueError, match="SHA256"):
        zh_eval.suite_for(args)


@pytest.mark.parametrize("evidence", [False, True])
def test_matched_replay_and_sealed_barrier(tmp_path, evidence):
    path = tmp_path / "data"
    zh_fact_data.publish(path, COUNTS, evidence=evidence)
    # The training entry point must never open a sealed split.
    for name in ("test.jsonl", "ood.jsonl"):
        (path / name).rename(tmp_path / name)
    tok = make_tokenizer()
    plans = zh_fact_data.freeze(path, tok, context=1024, repeats=2)
    a, val_a = replay(plans["A"], tok, 1025)
    b, val_b = replay(plans["B"], tok, 1025)
    assert val_a == val_b and len(val_a) == 2 * COUNTS["dev"]
    assert len(a) == len(b) == 4 * COUNTS["train"]
    assert [last_reply(r) for r in a] == [last_reply(r) for r in b]
    assert [r["inputs"] for r in a] == [r["inputs"] for r in b]
    assert sum(x == y for x, y in zip(a, b)) == len(a) // 2
    for rows, per_group in ((a, 2), (b, 4)):
        assert set(Counter(r["group_id"] for r in rows).values()) == {per_group}
        assert set(Counter(r["sample_id"] for r in rows).values()) == {2}
        assert all(r["supervised"] == len(tok.encode(last_reply(r))) + 1 for r in rows)
        assert all(not {"answerable", "evidence", "scoring"}.intersection(r) for r in rows)
    with pytest.raises(ValueError, match="overlong"):
        zh_fact_data.freeze(path, tok, context=12)
    with (path / "A/train.jsonl").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA256"):
        replay(plans["A"], tok, 1025)


def test_reject_invalid_options_and_competing_publishers(tmp_path):
    path = tmp_path / "data"
    for count in (0, -1, True):
        with pytest.raises(ValueError):
            zh_fact_data.publish(path, dict(COUNTS, ood=count))
        assert not path.exists()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(zh_fact_data.publish, path, COUNTS) for _ in range(2)]
        results = [job.exception() for job in jobs]
    assert results.count(None) == 1 and sum(isinstance(e, FileExistsError) for e in results) == 1
    with (path / "manifest.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="stale"):
        zh_fact_data.freeze(path, make_tokenizer(), context=1024)


@pytest.mark.parametrize("evidence", [False, True])
def test_dev_only_wording_controls(tmp_path, evidence):
    from eval.zh_factuality import factuality_report

    base = tmp_path / "base"
    extra = tmp_path / "extra"
    zh_fact_data.publish(base, COUNTS, evidence=evidence)
    zh_fact_data.publish(extra, COUNTS, evidence=evidence, controls=True)
    for rel in ("train.jsonl", "A/train.jsonl", "B/train.jsonl", "A/dev.jsonl", "B/dev.jsonl"):
        assert (base / rel).read_bytes() == (extra / rel).read_bytes()
    rows = read_training_rows(extra / "dev.jsonl")
    assert len(rows) == 33
    replies = []
    for row in rows:
        prompt, gold = [m["content"] for m in row["messages"]]
        assert public_check(prompt)(gold).status == "passed"
        replies.append({"id": row["id"] + "#1", "completion": gold, "finish_reason": "eos"})
    score = factuality_report(rows, replies)["final"]
    assert score["answerable_accuracy"]["hits"] == 21
    assert score["missing_fabrication"]["n"] == 6
    assert score["group_all_correct"]["hits"] == 3
    for i in range(3):
        group_rows = rows[i * 11 : (i + 1) * 11]
        assert group_rows[:7] == group("dev", i, seed=42, evidence=evidence)
        prompts = {r["skill"]: r["messages"][0]["content"] for r in group_rows}
        for x, y in (("true_premise", "false_premise"), ("date_control", "missing")):
            assert Counter(prompts[x]) == Counter(prompts[y])
        for x, y in (("natural", "natural_missing"), ("consistent", "conflict")):
            assert len(prompts[x]) == len(prompts[y])
            assert sum(a != b for a, b in zip(prompts[x].splitlines(), prompts[y].splitlines())) == 1
    with pytest.raises(ValueError, match="Incomplete"):
        factuality_report(rows[:-1], replies[:-1])
