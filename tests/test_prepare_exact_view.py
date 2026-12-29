"""Offline staging integration. Mutations and abrupt exits affect only pytest fixtures."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eval.strict import check_inventory
from nanochat.training_routes.admission import prompt_key
from scripts import prepare_exact_view as exact
from scripts.text_inventory import bind_view, fingerprints, prepare_view, verify_view
from tasks.lccc import LCCC


def write(path, values, name, offset=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({name: values, "source_position": range(offset, offset + len(values))}),
                   path, row_group_size=2)


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "source"
    for name, train1, train2, val in (
        ("base", ["Ａ  b", "甲", "甲"], ["甲", "乙", "A b"], ["A b", "valid", "valid"]),
        ("dialogue", [["问", "答", "再问", "再答", "无答"], ["问", "答", "再问", "再答"]],
         [["问", "答", "再问", "再答"], ["问", "不同"], ["新", "好"]],
         [["再问", "泄露"], ["无答", "有效"], ["valid", "跨源"], ["预留", "开发"]]),
    ):
        column = "text" if name == "base" else "turns"
        write(source / name / "train/a.parquet", train1, column)
        write(source / name / "train/nested/b.parquet", train2, column, 100)
        write(source / name / "val/file.parquet", val, column)
    return source, tmp_path / "cache", [{"messages": [{"role": "user", "content": "预留"}]}]


def test_compatible_inventory_retains_answers_and_first_source(inputs, tmp_path):
    source, cache, cases = inputs
    raw = fingerprints(source)
    original, _ = prepare_view(source, tmp_path / "old", cases)
    root, manifest = exact.prepare_exact_view(*inputs)
    assert manifest["identity"]["version"] == "exact-pairs-v2"
    assert fingerprints(source) == raw
    assert exact.prepare_exact_view(*inputs) == (root, manifest)
    assert manifest["stats"]["base/train"] == dict(rows=6, kept=4, exact_duplicates=2)
    assert manifest["stats"]["dialogue/train"] == dict(rows=5, kept=3, odd_tail_removed=1, exact_duplicates=2)
    assert {p: pq.read_table(root / p).to_pylist() for p in manifest["shards"] if "/val/" in p} == {
        p: pq.read_table(original / p).to_pylist() for p in fingerprints(original) if "/val/" in p}
    val = LCCC(root / "dialogue", "val")
    assert len(val) == 1 and val.get_example(0)["messages"][0]["content"] == "无答"
    train = LCCC(root / "dialogue", "train")
    assert [train.get_example_decision(i)["source_position"] for i in range(len(train))] == [0, 101, 102]
    assert train.get_example(1)["messages"][-1]["content"] == "不同"
    assert check_inventory(root / "training.sha256", samples={prompt_key("预留").hex()}) == manifest["inventory_digest"]
    assert set((original / "training.sha256").read_bytes().splitlines()) == set(
        (root / "training.sha256").read_bytes().splitlines())
    spec = dict(stages=[dict(mode=m, args=["--dataset-path=data/base"]) for m in ("tokenizer", "base")]
                + [dict(mode="sft", args=["--sft-dataset-path=data/dialogue"])])
    bind_view(spec, root, manifest)
    verify_view(Path(spec["parquet_view"]["directory"]), spec["parquet_view"])
    assert all(str(root) in stage["args"][0] for stage in spec["stages"])


@pytest.mark.parametrize("prepare", [prepare_view, exact.prepare_exact_view])
def test_test_shards_are_bound_but_stay_out_of_training_inventory(inputs, prepare):
    source, cache, cases = inputs
    test_path = source / "base/test/public.parquet"
    write(test_path, ["never exposed"], "text")
    root, manifest = prepare(source, cache, cases)
    assert manifest["shards"]["base/test/public.parquet"] == hashlib.sha256(test_path.read_bytes()).hexdigest()
    assert manifest["stats"]["base/test"]["kept"] == 1
    assert prompt_key("never exposed").hex().encode() not in (root / "training.sha256").read_bytes().splitlines()
    write(test_path, ["  A　b"], "text")
    with pytest.raises(ValueError, match="Test overlaps"):
        prepare(source, cache, cases)


def test_real_exit_then_resume_skips_completed_parts(inputs, tmp_path, monkeypatch):
    source, cache, cases = inputs
    child = """
import json, os, sys
from scripts import prepare_exact_view as exact
original = exact._prepare_part
def interrupt(work, index, *args):
    out = original(work, index, *args)
    if index == 2:
        os._exit(75)
    return out
exact._prepare_part = interrupt
exact.prepare_exact_view(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]))
"""
    interrupted = subprocess.run([sys.executable, "-c", child, str(source), str(cache), json.dumps(cases)],
                                 cwd=Path(__file__).resolve().parents[1], timeout=90)
    assert interrupted.returncode == 75
    assert len(list(cache.glob(".parts-*/*/receipt.json"))) == 3
    assert not list(cache.glob("*/manifest.json"))
    _, expected = exact.prepare_exact_view(source, tmp_path / "fresh", cases)
    calls = []
    original = exact._filter

    def count(path, *args):
        calls.append(path.name)
        return original(path, *args)

    monkeypatch.setattr(exact, "_filter", count)
    root, recovered = exact.prepare_exact_view(*inputs)
    assert recovered == expected and calls == ["b.parquet", "file.parquet", "file.parquet"]
    verify_view(root, expected)


@pytest.mark.parametrize("file", ["rows.parquet", "keys.bin", "prompts.sha256", "receipt.json"])
def test_damaged_partial_shard_fails_closed(inputs, file, monkeypatch):
    _, cache, _ = inputs
    original = exact._prepare_part

    def stop(work, index, *args):
        original(work, index, *args)
        raise OSError("injected interruption")

    with monkeypatch.context() as patch:
        patch.setattr(exact, "_prepare_part", stop)
        with pytest.raises(OSError, match="injected"):
            exact.prepare_exact_view(*inputs)
    path = next(cache.glob(f".parts-*/*/{file}"))
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed|checksum"):
        exact.prepare_exact_view(*inputs)
    assert not list(cache.glob("*/manifest.json"))


def test_replay_checks_the_actual_key_stream_after_receipt_scan(inputs, tmp_path, monkeypatch):
    source, cache, cases = inputs
    prepare = exact._prepare_part

    def stop_after_first(*args):
        prepare(*args)
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(exact, "_prepare_part", stop_after_first)
        with pytest.raises(OSError, match="interrupted"):
            exact.prepare_exact_view(*inputs)
    part = next(cache.glob(".parts-*/00000000"))
    keys = part / "keys.bin"
    original = keys.read_bytes()
    read = exact._read

    def replace_after_hash(path):
        receipt = read(path)
        if path.parent == part:
            # Hide the earlier 甲 and falsely suppress the later 乙, keeping the size unchanged.
            keys.write_bytes(original[:-32] + hashlib.sha256(b"base\0" + "乙".encode()).digest())
        return receipt

    with monkeypatch.context() as patch:
        patch.setattr(exact, "_read", replace_after_hash)
        with pytest.raises(ValueError, match="key stream changed"):
            exact.prepare_exact_view(*inputs)
    assert not list(cache.glob("*/manifest.json"))
    assert not (part.parent / "00000001").exists()
    keys.write_bytes(original)
    resumed = exact.prepare_exact_view(*inputs)[1]
    assert resumed == exact.prepare_exact_view(source, tmp_path / "fresh", cases)[1]


@pytest.mark.parametrize("split", ["train", "val"])
def test_reject_unknown_behavior_and_missing_turns(inputs, split):
    source, cache, _ = inputs
    path = source / "dialogue" / split / ("a.parquet" if split == "train" else "file.parquet")
    pq.write_table(pa.table({"turns": [["问题", "回答"]] * 2, "expected_behavior": [None, "typo"]}), path)
    with pytest.raises(ValueError, match="row 2: Invalid expected_behavior"):
        exact.prepare_exact_view(*inputs)
    write(path, ["missing"], "text")
    with pytest.raises(ValueError, match="Missing or duplicate turns column"):
        exact.prepare_exact_view(*inputs)
    assert not list(cache.glob("*/manifest.json"))


def test_null_behavior_is_distinct_from_valid_clarification(inputs):
    source, _, _ = inputs
    pq.write_table(pa.table({"turns": [["问题", "回答"]] * 3, "expected_behavior": [None, "clarify", None]}),
                   source / "dialogue/train/a.parquet")
    root, _ = exact.prepare_exact_view(*inputs)
    dataset = LCCC(root / "dialogue", "train")
    assert [dataset.get_example(i).get("expected_behavior") for i in range(len(dataset))] == [None, "clarify", None, None, None]


def test_concurrent_cache_and_strict_versions(inputs):
    source, cache, cases = inputs
    with ThreadPoolExecutor(2) as pool:
        left, right = pool.map(lambda _: exact.prepare_exact_view(*inputs), range(2))
    assert left == right
    root, manifest = left
    assert exact.prepare_exact_view(source, cache, [dict(messages="unseen")])[0] != root
    write(source / "base/train/a.parquet", ["异" * 65537 + "💬"], "text")
    assert exact.prepare_exact_view(*inputs)[0] != root
    verify_view(root, manifest)
    with pytest.raises(ValueError, match="Development prompt"):
        exact.prepare_exact_view(source, cache, cases + [dict(messages="再问")])
    with pytest.raises(ValueError, match="No independent"):
        exact.prepare_exact_view(source, cache, cases + [dict(messages="valid")])


def test_source_changed_and_orphaned_parts_cannot_poison_retry(inputs, tmp_path, monkeypatch):
    source, cache, cases = inputs
    target = source / "base/train/a.parquet"
    content = target.read_bytes()
    original = exact._snapshot

    def change(path, dest, digest):
        if path == target:
            write(path, ["changed"], "text")
        return original(path, dest, digest)

    with monkeypatch.context() as patch:
        patch.setattr(exact, "_snapshot", change)
        with pytest.raises(ValueError, match="sources changed"):
            exact.prepare_exact_view(*inputs)
    assert not list(cache.glob("*/manifest.json"))
    target.write_bytes(content)
    root, manifest = exact.prepare_exact_view(*inputs)
    assert manifest == exact.prepare_exact_view(source, tmp_path / "fresh", cases)[1]
    (root / "training.sha256").write_bytes(b"bad")
    with pytest.raises(ValueError, match="inventory changed"):
        exact.prepare_exact_view(*inputs)


@pytest.mark.parametrize("bad, expected", [([["未回答"]], "no_complete_pair"),
                                          ([["", "答"]], "empty_message"), (["string"], "schema")])
def test_invalid_data_cannot_be_published(inputs, bad, expected):
    source, cache, cases = inputs
    with pytest.raises(ValueError, match="outside"):
        exact.prepare_exact_view(source, source / "out", cases)
    write(source / "dialogue/train/a.parquet", bad, "turns")
    with pytest.raises(ValueError, match=expected):
        exact.prepare_exact_view(*inputs)
    assert not list(cache.glob("*/manifest.json"))


def test_cli_plan_gates_and_unchanged_data(inputs, tmp_path):
    from mid_fixture import isolated_mid_plan
    source, cache, _ = inputs
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(isolated_mid_plan(tmp_path)))
    result = subprocess.run([sys.executable, "-m", "scripts.prepare_exact_view", "--source", str(source),
                             "--cache", str(cache), "--plan", str(plan)], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    root = Path(json.loads(result.stdout)["directory"])
    assert root.is_dir() and (root / "manifest.json").is_file()
    assert json.loads((root / "manifest.json").read_bytes())["identity"]["raw"] == fingerprints(source)


def test_duplicates_can_empty_one_shard_but_keep_distinct_behavior(inputs):
    source, _, _ = inputs
    write(source / "base/train/nested/b.parquet", ["甲"], "text")
    pq.write_table(pa.table({"turns": [["问", "答"]] * 3, "expected_behavior": ["answer", "refuse", "answer"]}),
                   source / "dialogue/train/a.parquet")
    root, manifest = exact.prepare_exact_view(*inputs)
    assert not (root / "base/train/nested/b.parquet").exists()
    assert manifest["per_shard"]["base/train/nested/b.parquet"]["kept"] == 0
    dataset = LCCC(root / "dialogue", "train")
    assert [dataset.get_example(i)["expected_behavior"] for i in (0, 1)] == ["answer", "refuse"]


def test_empty_input_and_source_link_are_rejected(inputs):
    source, cache, _ = inputs
    pq.write_table(pa.table({"text": pa.array([], type=pa.string())}), source / "base/train/a.parquet")
    with pytest.raises(ValueError, match="empty shard"):
        exact.prepare_exact_view(*inputs)
    (source / "base/train/link.parquet").symlink_to(source / "base/val/file.parquet")
    with pytest.raises(ValueError, match="without links"):
        exact.prepare_exact_view(*inputs)
    assert not list(cache.glob("*/manifest.json"))
