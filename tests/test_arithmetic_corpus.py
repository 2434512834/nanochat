from hashlib import sha256
import json

import pytest

from data.arithmetic_corpus import ARMS, make_case, publish, read_tables
from data.reasoning_corpus import load_manifest, load_split
from nanochat.reasoning.arithmetic import OPERATIONS


@pytest.fixture
def tables(tmp_path):
    raw = tmp_path / "source"
    raw.mkdir()
    for sign, value in (("positive", 2), ("negative", -2)):
        for op, symbol in OPERATIONS.items():
            a, b = (0, value) if op == "division" else (0, 0)
            row = dict(id="same", title="原题", type=op, input=f"{a} {symbol} {b}",
                       operand_a=a, operand_b=b, answer="0")
            (raw / f"{sign}_{op}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return raw


def test_publish_matches_native_loader_and_preserves_source(tables, tmp_path):
    before = {p.name: p.read_bytes() for p in tables.iterdir()}
    root = tmp_path / "result"
    result = publish(tables, root)
    assert (result["original_rows"], result["unique_problems"], result["source_duplicate_ids"]) == (8, 5, 7)
    sources = json.loads((root / "audit" / "source_manifest.json").read_text())
    assert {n: v["sha256"] for n, v in sources.items()} == {n: sha256(b).hexdigest() for n, b in before.items()}
    for arm in ARMS:
        dev, test = root / arm / "development", root / arm / "sealed_test"
        assert load_manifest(dev)["publication_id"] == load_manifest(test)["publication_id"]
        rows = load_split(dev, "train")
        assert len({row["sample_id"] for row in rows}) == len(rows) == 5
        assert all("请计算" in row["messages"][0]["content"] for row in rows)
        train_groups = {row["group_id"] for row in rows}
        assert train_groups.isdisjoint(row["group_id"] for row in load_split(dev, "dev"))
        assert train_groups.isdisjoint(row["group_id"] for row in load_split(test, "test"))
        assert "test" not in load_manifest(dev)["files"]
    assert {p.name: p.read_bytes() for p in tables.iterdir()} == before
    with pytest.raises(FileExistsError):
        publish(tables, root)
    with (root / "C" / "development" / "train.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_split(root / "C" / "development", "train")


@pytest.mark.parametrize("operation,same", [("addition", True), ("multiplication", True),
                                             ("subtraction", False), ("division", False)])
def test_identity_keeps_order_but_group_collapses_commutative_operations(operation, same):
    # Equal magnitude of opposite sign makes both ordered division examples integral.
    left, right = [make_case((operation, a, b), "C", "train") for a, b in [(4, -4), (-4, 4)]]
    assert left["sample_id"] != right["sample_id"]
    assert (left["group_id"] == right["group_id"]) is same


@pytest.mark.parametrize("value,expect", [("{bad", "property name"), ('"9"', "unexpected")])
def test_rejects_bad_json_or_schema(tables, value, expect):
    (tables / "positive_addition.jsonl").write_text(value, encoding="utf-8")
    with pytest.raises(ValueError, match=expect):
        read_tables(tables)


def test_rejects_wrong_answer_without_publication(tables, tmp_path):
    p = tables / "positive_addition.jsonl"
    row = json.loads(p.read_text()) | {"answer": "1"}
    p.write_text(json.dumps(row), encoding="utf-8")
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="source answer"):
        publish(tables, output)
    assert not output.exists()
