import json
import pytest

from data.base.sample_lccc import main, prompt_key
from nanochat.data_quality.article_lineage import article_keys


def test_lccc_missing_source_does_not_reserve_publication_directory(tmp_path):
    destination = tmp_path / "output"
    args = ["--input-dir", str(tmp_path / "missing"), "--output-dir", str(destination)]
    for _ in range(2):
        with pytest.raises(FileNotFoundError, match="LCCC-base_train.json"):
            main(args)
        assert not destination.exists()


def test_lccc_sampling_is_reproducible_and_keeps_heldout_prompts_out_of_training(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    inputs = {
        "train": [[f"训练问题{i}", "答复", "后续问题"] for i in range(300)]
        + [["  测试问题? ", "答复"], ["验证问题1！", "答复"]],
        "valid": [[f"验证问题{i}", "答复"] for i in range(40)] + [["测试问题？", "答复"]],
        "test": [["测试问题", "答复"]],
    }
    for split, rows in inputs.items():
        (source / f"LCCC-base_{split}.json").write_text(json.dumps(rows), encoding="utf-8")

    for destination in (tmp_path / "first", tmp_path / "second"):
        main([
            "--input-dir", str(source), "--output-dir", str(destination),
            "--base-rows", "12", "--sft-rows", "6", "--val-rows", "4", "--test-rows", "1",
        ])

    first = tmp_path / "first"
    for file in first.iterdir():
        assert file.read_bytes() == (tmp_path / "second" / file.name).read_bytes()
    report = json.loads((first / "sampling.json").read_text(encoding="utf-8"))
    assert report["counts"]["train"]["heldout_prompt_overlap"] == 2
    assert report["counts"]["valid"]["test_prompt_overlap"] == 1

    prompts = {}
    for split in report["sample_rows"]:
        rows = [json.loads(line) for line in (first / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        original_split = {"train": "train", "val": "valid", "test": "test"}[split.rsplit("_", 1)[-1]]
        for row in rows:
            metadata = row["metadata"]
            origin, record = metadata["source_locator"].split("#record=")
            assert origin == f"LCCC-base_{original_split}.json"
            assert metadata["source_revision"] == "sha256:" + report["source_sha256"][original_split]
            assert article_keys(metadata, source=origin)
            raw = inputs[original_split][int(record) - 1]
            assert [message["content"] for message in row["messages"]] == raw[:2]
        rows = [[message["content"] for message in row["messages"]] for row in rows]
        assert all(len(row) == 2 for row in rows)
        keys = {prompt_key(row[0]) for row in rows}
        assert all(keys.isdisjoint(previous) for previous in prompts.values())
        prompts[split] = keys
