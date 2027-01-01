"""
Test the Task container machinery: slicing views, mixtures, and the
HubDataset parquet wrapper (in-memory, no network).

python -m pytest tests/test_tasks.py -v
"""


import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tasks.common import Task, TaskMixture, HubDataset, render_mc
from tasks.lccc import LCCC, classify_lccc_turns


class ToyTask(Task):
    """A trivial task: example i is just {'i': i, 'tag': tag}."""

    def __init__(self, n=10, tag="a", **kwargs):
        super().__init__(**kwargs)
        self.n = n
        self.tag = tag

    def num_examples(self):
        return self.n

    def get_example(self, index):
        return {"i": index, "tag": self.tag}


def test_task_full():
    task = ToyTask(n=10)
    assert len(task) == 10
    assert task[0] == {"i": 0, "tag": "a"}
    assert task[9] == {"i": 9, "tag": "a"}


def test_task_slicing():
    # a view of [5, 10) has 5 examples and maps logical to physical indices
    task = ToyTask(n=10, start=5, stop=10)
    assert len(task) == 5
    assert task[0]["i"] == 5
    # step slicing uses ceil division for the length
    task = ToyTask(n=10, start=0, stop=10, step=3) # 0, 3, 6, 9
    assert len(task) == 4
    assert [task[i]["i"] for i in range(4)] == [0, 3, 6, 9]


def test_sliced_task_cannot_read_adjacent_examples():
    task = ToyTask(n=8, start=2, stop=6, step=2)
    for index in (-1, 2):
        with pytest.raises(IndexError, match="outside the selected view"):
            task[index]
    assert [item["i"] for item in task] == [2, 4]
    assert len(ToyTask(n=8, start=10)) == 0
    assert len(ToyTask(n=8, stop=80)) == 8
    mixture = TaskMixture([task, task])
    assert sorted(example["i"] for example in mixture) == [2, 2, 4, 4]


@pytest.mark.parametrize("start,stop,expected", [(0, 4, [0, 1, 2, 3]), (4, 7, [4, 5, 6]), (7, 10, [7, 8, 9])],
                         ids=("train", "dev", "test"))
def test_task_split_views_cannot_cross_into_adjacent_partitions(start, stop, expected):
    view = ToyTask(start=start, stop=stop)
    assert [item["i"] for item in view] == expected
    for index in (-1, len(view), len(view) + 1):
        with pytest.raises(IndexError, match="outside the selected view"):
            view[index]


def test_mixture_covers_all_examples_deterministically():
    mixture = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert len(mixture) == 8
    examples = [mixture[i] for i in range(8)]
    # every example appears exactly once
    keys = sorted((ex["tag"], ex["i"]) for ex in examples)
    assert keys == [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2), ("b", 3), ("b", 4)]
    # the shuffle is deterministic: a second instance yields the same order
    mixture2 = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert examples == [mixture2[i] for i in range(8)]
    # and the tasks are actually interleaved, not concatenated
    assert [ex["tag"] for ex in examples] != ["a"] * 3 + ["b"] * 5


def test_mixture_oversampling():
    # passing a task twice doubles its examples
    mixture = TaskMixture([ToyTask(n=3), ToyTask(n=3)])
    assert len(mixture) == 6


def test_hub_dataset_rows():
    table = pa.table({"x": list(range(100)), "y": [str(i) for i in range(100)]})
    ds = HubDataset(table)
    assert len(ds) == 100
    assert ds[7] == {"x": 7, "y": "7"}


def test_hub_dataset_shuffle_matches_numpy():
    # the shuffle must reproduce datasets.Dataset.shuffle(seed) exactly,
    # which is a np.random.default_rng(seed) permutation
    table = pa.table({"x": list(range(100))})
    ds = HubDataset(table).shuffle(seed=42)
    perm = np.random.default_rng(42).permutation(100)
    assert [ds[i]["x"] for i in range(100)] == [int(p) for p in perm]
    # shuffling returns a view; the original order is untouched
    assert HubDataset(table)[0] == {"x": 0}


def test_render_mc_letter_binding():
    query = render_mc("What is 1+1?", ("A", "B"), ("1", "2"))
    # the letter must directly follow '=' with no whitespace, so that the
    # prompt token for "A" matches the assistant's bare "A" response token
    assert "=A\n" in query and "=B\n" in query


def test_lccc_reads_row_groups_and_keeps_complete_replies(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    first = pa.table({"turns": [["你好", "你好呀", "再问一句"], ["问题", " "]]})
    pq.write_table(first, train / "part-00000.parquet", row_group_size=1)
    pq.write_table(pa.table({"turns": [["晚安", "明天见"]], "expected_behavior": ["answer"]}),
                   train / "part-00001.parquet")

    lccc = LCCC(tmp_path, "train")
    assert len(lccc) == 3
    assert lccc[0] == {"messages": [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好呀"},
    ]}
    assert lccc[1] is None
    assert lccc[2]["messages"][-1]["content"] == "明天见"
    assert lccc[2]["expected_behavior"] == "answer"
    assert lccc[0]["messages"][0]["content"] == "你好"


def test_lccc_serializes_concurrent_row_group_eviction(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import pickle

    train = tmp_path / "train"
    train.mkdir()
    turns = [[f"question {index}", f"answer {index}"] for index in range(48)]
    pq.write_table(pa.table({"turns": turns}), train / "part.parquet", row_group_size=1)
    monkeypatch.setattr("tasks.lccc.ROW_GROUP_CACHE_BYTES", 110)
    dataset = LCCC(tmp_path, "train")
    indexes = [(index * 17) % len(turns) for index in range(512)]

    def answer(index):
        return dataset[index]["messages"][-1]["content"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(answer, indexes)) == [turns[index][-1] for index in indexes]
    assert dataset._cached_bytes == sum(table.nbytes for table in dataset._row_group_cache.values())
    assert pickle.loads(pickle.dumps(dataset))[7] == dataset[7]


def test_lccc_decisions_trace_tail_trim_and_rejections(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    pq.write_table(pa.table({
        "turns": [
            ["你好", "你好呀", "后续提问"],
            ["问题", ""],
            ["仅有提问"],
            ["用户", "助手"],
        ],
        "sample_id": ["one", "two", "three", "four"],
    }), train / "part.parquet", row_group_size=2)
    dataset = LCCC(tmp_path, "train")
    assert dataset.get_example_decision(0)["reason_code"] == "trimmed_unanswered_user"
    assert dataset.get_example_decision(0)["retained_turns"] == 2
    assert dataset.get_example_decision(0)["sample_id"] == "one"
    assert dataset.get_example_decision(1)["reason_code"] == "empty_message"
    assert dataset.get_example_decision(2)["reason_code"] == "no_complete_pair"
    assert dataset.get_example_decision(3)["reason_code"] == "complete"
    assert classify_lccc_turns(["user", None])["reason_code"] == "invalid_turn_type"


@pytest.mark.parametrize("completion,expected", [
    ("def add(a, b): return a + b", True),
    ("def add(a, b): return 0", False),
    ("raise SystemExit(0)", False),
    ("import sys\nsys.exit(0)", False),
    ("import os\nos._exit(0)", False),
    ("def add(a, b): raise SystemExit(0)", False),
    ("print('candidate output', end='')\ndef add(a, b): return a + b", True),
    ("print = None\ndef add(a, b): return a + b", True),
])
def test_humaneval_requires_tests_to_finish(completion, expected):
    from eval.humaneval import HumanEval

    # Avoid downloading a dataset: exercise its real subprocess scoring path.
    task = object.__new__(HumanEval)
    conversation = {
        "messages": [{"role": "user", "content": "def add(a, b):\n    pass\n"}],
        "entry_point": "add",
        "test": "def check(candidate):\n    assert candidate(2, 3) == 5",
    }
    assert task.evaluate(conversation, completion) is expected
