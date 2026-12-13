import json

import pytest

from data.verifiable_tasks import TASKS, answer_for, generate_split, load_split, write_dataset


def test_verifiable_tasks_are_reproducible_and_split_isolated(tmp_path):
    output = tmp_path / "tasks"
    manifest = write_dataset(output, train_per_task=12, dev_per_task=5, test_per_task=5, seed=7)
    assert manifest["split_group_disjoint"]
    assert manifest["split_template_family_disjoint"]
    rows = {split: [json.loads(line) for line in (output / f"{split}.jsonl").read_text().splitlines()]
            for split in ("train", "dev", "test")}
    for split, entries in rows.items():
        assert len(entries) == (12 if split == "train" else 5) * len(TASKS)
        assert all(entry["answer"] == answer_for(entry["task"], entry["operands"]) for entry in entries)
        assert all(entry["messages"][-1]["content"] == entry["answer"] for entry in entries)
    assert not ({row["group_id"] for row in rows["train"]} & {row["group_id"] for row in rows["test"]})
    assert rows["train"][:12] == generate_split("train", "copy", 12, 7)
    assert load_split(output, "train", for_training=True) == rows["train"]
    with pytest.raises(ValueError, match="train split"):
        load_split(output, "test", for_training=True)
    with pytest.raises(FileExistsError):
        write_dataset(output, train_per_task=12, dev_per_task=5, test_per_task=5, seed=7)
    with (output / "train.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_split(output, "train")
