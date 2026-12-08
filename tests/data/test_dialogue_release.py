import gzip
import json
import sqlite3
from contextlib import closing

import pytest

from data.sft.audit_dialogue_corpus import Source
from data.sft.dialogue_release import diagnose, initialize, rebuild, repair, retained_findings
from tasks.local_sft import LocalSFT


def dialogue(user, answer):
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}


@pytest.mark.parametrize("isolate_test", [True, False])
def test_cross_split_repair_requires_usable_test_copy(tmp_path, isolate_test):
    duplicate = dialogue("今天什么时候休息？", "今天傍晚休息。")
    test_copy = duplicate
    if isolate_test:
        test_copy = {"messages": duplicate["messages"] + dialogue(
            "如何联系你？", "请发邮件到 alice@example.com。"
        )["messages"]}
    inputs = {
        "train": [duplicate, dialogue("今天适合散步吗？", "今天适合散步。")],
        "val": [dialogue("今天天气怎么样？", "今天阳光充足。")],
        "test": [test_copy, dialogue("现在可以回家吗？", "现在可以回家。")],
    }
    sources = []
    for split, rows in inputs.items():
        path = tmp_path / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        sources.append(Source("case", split, path))
    before = [source.path.read_bytes() for source in sources]
    output = tmp_path / "candidate"
    report = rebuild(sources, output, expected={key: len(rows) for key, rows in inputs.items()})
    assert report["findings"]["cross_supervision_pairs"] == 1
    assert report["gates"]["overall_release_gate"] == "BLOCKED"
    retained = LocalSFT(output / "cleaned/train.jsonl").rows
    assert (duplicate in retained) == isolate_test
    with gzip.open(output / "repair/quarantine.jsonl.gz", "rt", encoding="utf-8") as handle:
        quarantined = [json.loads(line) for line in handle]
    if isolate_test:
        assert [(row["split"], row["reason"]) for row in quarantined] == [("test", "ineligible:content_safety")]
    else:
        assert [(row["split"], row["reason"]) for row in quarantined] == [("train", "cross_split_supervision")]
        assert quarantined[0]["retained_record_id"] is not None
    assert report["remaining_cross_supervision_contexts"] == 0
    assert before == [source.path.read_bytes() for source in sources]


def test_partially_overlapping_validation_remains_a_valid_witness_for_train():
    with closing(sqlite3.connect(":memory:")) as db:
        initialize(db)
        for row, priority in enumerate((0, 1, 2), 1):
            db.execute("INSERT INTO record(id,priority,identity,payload) VALUES (?,?,?,?)",
                       (row, priority, bytes([row]), "{}"))
        db.executemany("INSERT INTO target VALUES (?,?,?,?,?,?)", [
            (b"test-only", b"answer", 1, 2, 0, 1),
            (b"test-only", b"answer", 2, 2, 1, 2),
            (b"val-train", b"answer", 2, 4, 1, 2),
            (b"val-train", b"answer", 3, 2, 2, 1),
        ])
        assert diagnose(db)["cross_supervision_pairs"] == 2
        repair(db)
        assert db.execute("SELECT id,reason,representative FROM action ORDER BY id").fetchall() == [
            (3, "cross_split_supervision", 2),
        ]
        assert retained_findings(db) == (1, 0)


@pytest.mark.parametrize("eligible_eval", [False, True])
def test_supervision_conflicts_require_eligible_evidence(eligible_eval):
    with closing(sqlite3.connect(":memory:")) as db:
        initialize(db)
        db.executemany("INSERT INTO record(id,priority,status,payload) VALUES (?,?,?,?)", [
            (1, 0, "eligible" if eligible_eval else "content_safety", "{}" if eligible_eval else None),
            (2, 2, "eligible", "{}"),
        ])
        db.executemany("INSERT INTO target VALUES(?,?,?,?,?,?)", [
            (b"context", b"eval", 1, 2, 0, 1),
            (b"context", b"train", 2, 2, 2, 1),
        ])
        assert diagnose(db)["supervision_conflicts"] == 1
        repair(db)
        expected = [(2, "supervision_conflict")] if eligible_eval else [(1, "ineligible:content_safety")]
        assert db.execute("SELECT id,reason FROM action").fetchall() == expected


def test_single_turn_representative_survives_full_dialogue_dedup():
    with closing(sqlite3.connect(":memory:")) as db:
        initialize(db)
        db.executemany("INSERT INTO record(id,priority,status,identity,payload) VALUES (?,2,'eligible',?,'{}')",
                       [(1, b"multi"), (2, b"multi"), (3, b"single")])
        db.executemany("INSERT INTO target VALUES(?,?,?,?,?,?)", [
            (b"context", b"answer", 1, 2, 2, 2),
            (b"context", b"answer", 2, 2, 2, 2),
            (b"context", b"answer", 3, 2, 2, 1),
        ])
        diagnose(db)
        repair(db)
        assert db.execute("SELECT id,reason,representative FROM action ORDER BY id").fetchall() == [
            (2, "duplicate_dialogue", 1),
            (3, "single_turn_covered_by_multiturn", 1),
        ]


def test_quarantined_evaluation_conflict_is_not_training_evidence():
    with closing(sqlite3.connect(":memory:")) as db:
        initialize(db)
        db.executemany("INSERT INTO record(id,priority,status,payload) VALUES (?,?,'eligible','{}')",
                       [(1, 1), (2, 1), (3, 2)])
        db.executemany("INSERT INTO target VALUES(?,?,?,?,?,?)", [
            (b"context", b"val-first", 1, 2, 1, 1),
            (b"context", b"val-second", 2, 2, 1, 1),
            (b"context", b"train", 3, 2, 2, 1),
        ])
        diagnose(db)
        repair(db)
        assert db.execute("SELECT id,reason FROM action ORDER BY id").fetchall() == [
            (1, "supervision_conflict"),
            (2, "supervision_conflict"),
        ]


@pytest.mark.parametrize("coverage", ["partial", "complete", "different_truncation"])
def test_cross_split_multiturn_requires_whole_record_coverage(tmp_path, coverage):
    first = dialogue("你的名字是什么？", "我叫小明。")
    second = dialogue("你喜欢什么水果？", "我喜欢苹果。")
    train = {"messages": first["messages"] + second["messages"]}
    test = first if coverage == "partial" else train
    if coverage == "different_truncation":
        test = {**train, "sft_options": {"truncation": "error"}}
    data = {
        "train": [train, dialogue("训练备用问题？", "训练备用回答。")],
        "val": [dialogue("今天会下雨吗？", "今天晴天。")],
        "test": [test],
    }
    sources = []
    for split, rows in data.items():
        path = tmp_path / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        sources.append(Source("test-case", split, path))
    output = tmp_path / "candidate"
    report = rebuild(sources, output)
    assert (train in LocalSFT(output / "cleaned/train.jsonl").rows) == (coverage != "complete")
    review = [json.loads(line) for line in
              (output / "repair/partial_overlap_review.jsonl").read_text(encoding="utf-8").splitlines()]
    if coverage == "complete":
        assert not review
        assert report["remaining_cross_supervision_contexts"] == 0
    else:
        assert len(review) == 1
        assert review[0]["payload"] == train
        assert review[0]["position"] == "1"
        assert len(review[0]["supervision_targets"]) == 2
        assert len(review[0]["matches"]) == (1 if coverage == "partial" else 2)
        assert report["gates"]["cross_split_leakage_gate"] == "BLOCKED"


def test_disjoint_witnesses_cannot_jointly_cover_training_record():
    with closing(sqlite3.connect(":memory:")) as db:
        initialize(db)
        db.executemany("INSERT INTO record(id,priority,status,identity,payload) VALUES (?,?,'eligible',?,'{}')",
                       [(1, 0, b"first"), (2, 1, b"second"), (3, 2, b"train")])
        db.executemany("INSERT INTO target VALUES(?,?,?,?,?,?)", [
            (b"first", b"a", 1, 2, 0, 1), (b"second", b"b", 2, 2, 1, 1),
            (b"first", b"a", 3, 2, 2, 2), (b"second", b"b", 3, 4, 2, 2),
        ])
        diagnose(db)
        repair(db)
        assert db.execute("SELECT id FROM action").fetchall() == []
