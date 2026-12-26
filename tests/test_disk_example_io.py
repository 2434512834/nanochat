"""Disk-backed stage preparation preserves the logical order and the sampler RNG."""

from contextlib import ExitStack, contextmanager
import hashlib
import json
import random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nanochat.training_routes import disk_examples
from nanochat.training_routes.agent_examples import StageExample
from nanochat.training_routes.disk_examples import DiskExamples
from nanochat.training_routes.sampling import draw, prepare_datasets
from scripts.stage_train import load_examples


def _pair(name, left, right, identity=None):
    def seq(n):
        return ([5] * n, [-100] * (n - 1) + [6])

    return StageExample((seq(left), seq(right)), {"identity": identity or name, "sample_id": name})


def _names(data):
    return [row.info["sample_id"] for row in data]


def test_stage_loader_appends_without_seeking_per_line(tmp_path, monkeypatch):
    original = disk_examples.TemporaryFile

    @contextmanager
    def traced(**kwargs):
        with original(**kwargs) as file:
            yield Mock(wraps=file)

    monkeypatch.setattr(disk_examples, "TemporaryFile", traced)
    path = tmp_path / "pairs.jsonl"
    records = [dict(name=f"示例{i}", teacher="local") for i in range(50)]
    raw = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records).encode()
    path.write_bytes(raw)
    with ExitStack() as resources:
        data, binding = load_examples(path, lambda row: [_pair(row["name"], 7, 9)], storage=resources)
        assert binding["sha256"] == hashlib.sha256(raw).hexdigest()
        assert binding["teacher_counts"] == {"local": len(records)}
        data.file.seek.assert_not_called()
        assert _names(data) == [item["name"] for item in records]


def test_append_after_reorder_and_generator_reads_preserves_every_offset():
    with ExitStack() as resources:
        data = DiskExamples(resources)
        data.extend([_pair("a", 2, 3), _pair("b", 1, 5), _pair("c", 4, 5)])
        data.retain([2, 0])
        assert data[-1].info["sample_id"] == "a"

        def more():
            yield data[1]
            yield data[0]
            yield _pair("d", 7, 1)

        data.extend(more())
        assert _names(data[:]) == ["c", "a", "a", "c", "d"]
        assert _names(data[::-2]) == ["d", "a", "c"]
        with pytest.raises(TypeError):
            data.extend([object()])
        assert len(data) == 5
        data.extend([_pair("e", 1, 1)])
        assert _names(data) == ["c", "a", "a", "c", "d", "e"]
    assert data.file.closed


@pytest.mark.parametrize("guard", ["off", "reject", "dedup"])
def test_disk_length_curriculum_reads_once_with_stable_ties_and_resume(guard):
    train = [_pair("a", 2, 5), _pair("b", 3, 1), _pair("c", 3, 1),
             _pair("a2", 2, 5, "a"), _pair("d", 1, 2)]
    replay = [_pair("b2", 3, 1, "b"), _pair("e", 2, 2)]
    expected = (["d", "b", "c", "a"], ["e"]) if guard == "dedup" else (
        ["d", "b", "c", "a", "a2"], ["e", "b2"])
    args = SimpleNamespace(sampler="length", data_guard=guard, steps=10, initial_fraction=.25)
    with ExitStack() as resources:
        disk = {}
        memory = {"train": train.copy(), "replay": replay.copy()}
        for name, rows in memory.items():
            dataset = disk[name] = DiskExamples(resources)
            dataset.extend(rows)
            dataset.file = Mock(wraps=dataset.file)
        prepare_datasets(disk, [], args)
        for name, dataset in disk.items():
            assert dataset.file.readline.call_count == len(memory[name])
        prepare_datasets(memory, [], args)
        for name, names in zip(disk, expected, strict=True):
            assert _names(disk[name]) == _names(memory[name]) == names
            assert list(disk[name]) == memory[name]
            rng = random.Random(625)
            for update in range(1, 5):
                draw(memory[name], rng, args, update, None)
            restored = random.Random()
            restored.setstate(rng.getstate())
            for update in range(5, 11):
                control = draw(memory[name], rng, args, update, None)
                replayed = draw(disk[name], restored, args, update, None)
                assert replayed == control and replayed.info == control.info
            assert restored.getstate() == rng.getstate()


def test_disk_length_guards_still_reject_leaks_and_empty_sources():
    args = SimpleNamespace(data_guard="dedup", sampler="length", preference="dpo")
    row = _pair("a", 2, 2)
    with ExitStack() as resources:
        train, replay = DiskExamples(resources), DiskExamples(resources)
        train.extend([_pair("b", 2, 2), row])
        replay.extend([_pair("a2", 2, 2, "a")])
        with pytest.raises(ValueError, match="Validation leakage in train"):
            prepare_datasets({"train": train}, [replay], args)
        with pytest.raises(ValueError, match="Duplicate preference pairs"):
            prepare_datasets({"train": train}, [replay, replay], args)
        with pytest.raises(ValueError, match="No samples remaining in replay"):
            prepare_datasets({"train": train, "replay": replay}, [], args)
