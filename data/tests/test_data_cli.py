import json

import pyarrow.parquet as pq
import pytest
import yaml

from data.cli import main


def test_cli_inspect_validate_and_convert(tmp_path, capsys):
    input_root = tmp_path / "raw data"
    dataset = input_root / "source"
    dataset.mkdir(parents=True)
    split_files = {
        "train": "source_train.jsonl",
        "val": "source_val.jsonl",
        "test": "source_test.jsonl",
    }
    for split, filename in split_files.items():
        (dataset / filename).write_text(
            json.dumps({"content": f"{split} document", "score": 1}) + "\n", encoding="utf-8",
        )
    config = tmp_path / "datasets.yaml"
    yaml_output = tmp_path / "yaml-output"
    config.write_text(yaml.safe_dump({
        "output_dir": str(yaml_output),
        "datasets": [{
            "name": "example",
            "path": "source",
            "text_field": "content",
            "split_files": split_files,
        }],
    }), encoding="utf-8")
    input_args = ["--config", str(config), "--dataset-path", str(input_root)]

    assert main(["inspect", *input_args]) == 0
    inspection = {source["split"]: source for source in json.loads(capsys.readouterr().out)}
    assert inspection["train"]["samples"][0]["fields"] == {"content": "str", "score": "int"}
    assert inspection["train"]["samples"][0]["preview"] == "train document"

    assert main(["validate", *input_args]) == 0
    assert all(source["valid_records"] == 1 for source in json.loads(capsys.readouterr().out))

    output_root = tmp_path / "override"
    assert main(["convert", *input_args, "--output-dir", str(output_root)]) == 0
    assert json.loads(capsys.readouterr().out)
    assert not yaml_output.exists()
    for split in split_files:
        shards = list((output_root / "example" / split).glob("*.parquet"))
        assert len(shards) == 1
        assert pq.read_table(shards[0]).column("text").to_pylist() == [f"{split} document"]


def test_cli_validation_reports_bad_record(tmp_path, capsys):
    source = tmp_path / "records.ndjson"
    source.write_text('{"text": "valid"}\nbad json\n', encoding="utf-8")
    config = tmp_path / "datasets.yaml"
    config.write_text("datasets:\n  - name: example\n    path: records.ndjson\n", encoding="utf-8")

    assert main(["validate", "--config", str(config), "--dataset-path", str(tmp_path)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report[0]["valid_records"] == 1
    assert report[0]["invalid_records"] == 1
    assert report[0]["errors"][0]["position"] == 2


@pytest.mark.parametrize("command", ["inspect", "validate", "convert"])
def test_cli_reports_mixed_formats_with_dataset_name(tmp_path, capsys, command):
    raw = tmp_path / "示例"
    nested = raw / "nested"
    nested.mkdir(parents=True)
    (raw / "one.txt").write_text("some text", encoding="utf-8")
    (nested / "two.jsonl").write_text('{"text":"more text"}\n', encoding="utf-8")
    output = tmp_path / "output"
    args = [command, "--dataset-path", str(raw)]
    if command == "convert":
        args.extend(["--output-dir", str(output)])

    assert main(args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "示例数据集下，数据类型不统一\n"
    assert not output.exists()


def test_cli_scans_explicit_directory_recursively(tmp_path, capsys):
    raw = tmp_path / "my corpus"
    for split in ("train", "val", "test"):
        directory = raw / split / "one" / "two"
        directory.mkdir(parents=True)
        (directory / "part.txt").write_text(f"{split} content", encoding="utf-8")
    input_args = ["--dataset-path", str(raw)]

    assert main(["inspect", *input_args]) == 0
    inspection = json.loads(capsys.readouterr().out)
    assert [(source["split"], source["samples"][0]["preview"]) for source in inspection] == [
        ("train", "train content"), ("val", "val content"), ("test", "test content"),
    ]

    output = tmp_path / "output"
    assert main(["convert", *input_args, "--output-dir", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)[0]["rows_read"] == 3
    for split in ("train", "val", "test"):
        shard, = (output / raw.name / split).glob("*.parquet")
        assert pq.read_table(shard)["text"].to_pylist() == [f"{split} content"]


@pytest.mark.parametrize("preserve_turns", [False, True])
@pytest.mark.parametrize("folder_name", ["LCCC-base-split", "source"])
def test_cli_direct_lccc_folder_keeps_preset_split_files(tmp_path, capsys, preserve_turns, folder_name):
    raw = tmp_path / folder_name
    nested = raw / "nested"
    nested.mkdir(parents=True)
    split_names = {"train": "train", "val": "valid", "test": "test"}
    dialogues = {split: [split, "sample\ncontinues"] for split in split_names}
    for split, suffix in split_names.items():
        (nested / f"LCCC-base_{suffix}.json").write_text(
            json.dumps([dialogues[split]]), encoding="utf-8",
        )

    assert main(["inspect", "--dataset-path", str(raw)]) == 0
    inspection = json.loads(capsys.readouterr().out)
    assert [(source["dataset"], source["split"], source["samples"][0]["preview"]) for source in inspection] == [
        ("lccc_base", split, "\n".join(dialogues[split])) for split in split_names
    ]

    output = tmp_path / "output"
    destination = output / "lccc_base"
    destination.mkdir(parents=True)
    args = ["convert", "--dataset-path", str(raw), "--output-dir", str(output)]
    if preserve_turns:
        args.append("--preserve-turns")
    assert main(args) == 0
    [manifest] = json.loads(capsys.readouterr().out)
    assert manifest["rows_read"] == 3
    assert json.loads((destination / "manifest.json").read_text(encoding="utf-8")) == manifest
    for split, turns in dialogues.items():
        [shard] = manifest["splits"][split]["shards"]
        expected = {"text": ["\n".join(turns)]}
        if preserve_turns:
            expected["turns"] = [turns]
        actual = pq.read_table(destination / shard).to_pydict()
        for column, values in expected.items():
            assert actual[column] == values
        assert actual["domain"] == ["general"]
        for column in ("sample_id", "source_id", "source_file", "source_position",
                       "raw_sha256", "normalized_sha256"):
            assert len(actual[column]) == 1
            assert actual[column][0]
