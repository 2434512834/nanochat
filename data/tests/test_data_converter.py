import json

import pyarrow.parquet as pq
import pytest

from data.parquet import convert_to_parquet as conversion
from data.parquet.convert_to_parquet import SPLITS, convert_datasets, iter_dataset_sources


def _make_presplit_dataset(root):
    directory = root / "LCCC"
    directory.mkdir()
    split_files = {"train": "train.json", "val": "valid.json", "test": "test.json"}
    for split, name in split_files.items():
        count = 5 if split == "train" else 1
        dialogues = [[f"{split}-{index}", "你好"] for index in range(count)]
        (directory / name).write_text(json.dumps(dialogues, ensure_ascii=False), encoding="utf-8")
    return {
        "name": "lccc",
        "path": "LCCC",
        "record_type": "dialogue_turns",
        "split_files": split_files,
    }


def _read_split(root, name, split):
    files = sorted((root / name / split).glob("*.parquet"))
    return [text for file in files for text in pq.read_table(file)["text"].to_pylist()]


def test_document_identity_survives_conversion_and_keeps_chapters_together(tmp_path):
    rows = [{"book": f"book-{i}", "text": f"book {i} chapter {j}"}
            for i in range(30) for j in range(3)]
    (tmp_path / "books.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    config = {
        "datasets": [{"name": "books", "path": "books.jsonl", "document_id_field": "book"}],
        "split_ratios": {"train": 0.5, "val": 0.25, "test": 0.25},
    }
    output = tmp_path / "out"
    convert_datasets(config, tmp_path, output)
    splits_by_book = {}
    actual = []
    for split in SPLITS:
        for path in (output / "books" / split).glob("*.parquet"):
            for row in pq.read_table(path, columns=["text", "source_document_id"]).to_pylist():
                book = row["source_document_id"]
                assert splits_by_book.setdefault(book, split) == split
                actual.append((book, row["text"]))
    assert sorted(actual) == sorted((row["book"], row["text"]) for row in rows)


def test_document_identity_rejects_preassigned_split_conflict(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {split: f"{split}.jsonl" for split in SPLITS}
    for split, name in files.items():
        row = {"book": "different" if split == "test" else "shared", "text": f"{split} chapter"}
        (raw / name).write_text(json.dumps(row) + "\n", encoding="utf-8")
    config = {"datasets": [{
        "name": "books", "path": "raw", "split_files": files, "document_id_field": "book",
    }]}
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Document identity crosses splits"):
        convert_datasets(config, tmp_path, output)
    assert not (output / "books" / "manifest.json").exists()


def test_unterminated_csv_blocks_publication_and_allows_corrected_retry(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {split: f"{split}.csv" for split in SPLITS}
    for split, name in files.items():
        (raw / name).write_text(f"text\n{split}\n", encoding="utf-8")
    train = raw / files["train"]
    train.write_text('text\nbefore\n"truncated\nlater\n', encoding="utf-8")
    config = {"datasets": [{"name": "docs", "path": "raw", "split_files": files}]}
    output = tmp_path / "converted"
    with pytest.raises(ValueError, match="unterminated"):
        convert_datasets(config, tmp_path, output)
    assert not (output / "docs").exists()
    assert not list(output.glob(".convert-*"))

    train.write_text('text\nbefore\n"completed\nfield"\nlater\n', encoding="utf-8")
    convert_datasets(config, tmp_path, output)
    assert _read_split(output, "docs", "train") == ["before", "completed\nfield", "later"]


@pytest.mark.parametrize("extension", ["json", "jsonl"])
def test_excessive_json_depth_rejects_only_affected_record_before_hashing(tmp_path, extension):
    raw = tmp_path / "raw"
    raw.mkdir()
    files = {split: f"{split}.{extension}" for split in SPLITS}
    deep = '{"text":"deep","meta":' + "[" * 1100 + "]" * 1100 + "}"
    for split, name in files.items():
        rows = [json.dumps({"text": split})]
        if split == "train":
            rows.extend([deep, '{"text":"after"}'])
        payload = "[" + ",".join(rows) + "]" if extension == "json" else "\n".join(rows)
        (raw / name).write_text(payload, encoding="utf-8")

    config = {"datasets": [{"name": "docs", "path": "raw", "split_files": files}]}
    output = tmp_path / "converted"
    [manifest] = convert_datasets(config, tmp_path, output)
    assert manifest["rows_read"] == 5 and manifest["rows_skipped"] == 1
    assert _read_split(output, "docs", "train") == ["train", "after"]
    rejection = json.loads((output / "docs" / "rejections.jsonl").read_text(encoding="utf-8"))
    assert rejection["source_position"] == 2 and rejection["reason_codes"] == ["reader_error"]
    assert rejection["reasons"][0]["detail"] == "JSON record exceeds maximum nesting depth"


def test_conversion_rejects_source_changed_during_read(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    for split, values in (("train", ["first", "second"]),
                          ("val", ["validation"]), ("test", ["testing"])):
        (sources / f"{split}.jsonl").write_text(
            "".join(json.dumps({"text": value}) + "\n" for value in values), encoding="utf-8",
        )
    config = {"datasets": [{"name": "sample", "path": ".", "split_files": {
        split: f"{split}.jsonl" for split in SPLITS
    }}]}
    original_iter_records = conversion.iter_records

    def change_source_after_first_record(path, options):
        for index, record in enumerate(original_iter_records(path, options)):
            yield record
            if path.name == "train.jsonl" and index == 0:
                replacement = path.with_suffix(".replacement")
                replacement.write_bytes(path.read_bytes().replace(b"first", b"other"))
                replacement.replace(path)

    monkeypatch.setattr(conversion, "iter_records", change_source_after_first_record)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Source file changed during conversion"):
        convert_datasets(config, sources, output)
    assert not (output / "sample").exists()


def test_presplit_dialogues_keep_splits_and_trailing_shards(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    output = tmp_path / "输出"
    config = {
        "datasets": [_make_presplit_dataset(sources)],
        "rows_per_shard": 2,
        "row_group_size": 1,
    }
    selected = list(iter_dataset_sources(config, sources))
    assert [(split, path.name) for _, split, path, _ in selected] == [
        ("train", "train.json"), ("val", "valid.json"), ("test", "test.json"),
    ]

    [manifest] = convert_datasets(config, sources, output, workers=2)

    assert _read_split(output, "lccc", "train") == [f"train-{index}\n你好" for index in range(5)]
    assert _read_split(output, "lccc", "val") == ["val-0\n你好"]
    assert _read_split(output, "lccc", "test") == ["test-0\n你好"]
    assert manifest["splits"]["train"]["shards"] == [
        "train/part-00000.parquet", "train/part-00001.parquet", "train/part-00002.parquet",
    ]
    assert manifest["rows_read"] == 7
    assert manifest["rows_skipped"] == 0
    on_disk = json.loads((output / "lccc" / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    assert pq.ParquetFile(output / "lccc" / "train" / "part-00000.parquet").num_row_groups == 2


def test_exact_dedup_keeps_row_group_limit_and_checks_legacy_reuse(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    for split, values in (("train", ["shared", "first", "second"]),
                          ("val", ["shared"]), ("test", ["testing"])):
        (sources / f"{split}.jsonl").write_text(
            "".join(json.dumps({"text": value}) + "\n" for value in values), encoding="utf-8",
        )
    config = {"row_group_size": 1, "datasets": [{"name": "sample", "path": ".",
              "duplicate_policy": "drop", "split_files": {split: f"{split}.jsonl" for split in SPLITS}}]}
    output = tmp_path / "output"
    [manifest] = convert_datasets(config, sources, output)
    assert _read_split(output, "sample", "train") == ["first", "second"]
    shard = manifest["splits"]["train"]["shards"][0]
    assert pq.ParquetFile(output / "sample" / shard).num_row_groups == 2
    assert convert_datasets(config, sources, output, reuse_existing=True) == [manifest]

    rewrite = conversion._drop_exact_duplicates
    monkeypatch.setattr(conversion, "_drop_exact_duplicates",
                        lambda directory, splits, integrity, connection, size:
                        rewrite(directory, splits, integrity, connection, 1024))
    legacy = tmp_path / "legacy"
    convert_datasets(config, sources, legacy)
    with pytest.raises(ValueError, match="exceeds row_group_size=1"):
        convert_datasets(config, sources, legacy, reuse_existing=True)


def test_multiple_datasets_and_stable_unsplit_groups(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "faq.jsonl").write_text(
        "\n".join(json.dumps({"question": f"question-{i}"}) for i in range(150))
        + '\n{"question":"question-17"}\n{\n{"irrelevant":true}\n',
        encoding="utf-8",
    )
    config = {
        "datasets": [
            {"name": "faq", "path": "faq.jsonl", "text_field": "question"},
            _make_presplit_dataset(sources),
        ],
        "split_ratios": {"train": 0.5, "val": 0.25, "test": 0.25},
    }
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    manifests = convert_datasets(config, sources, serial)
    assert [manifest["name"] for manifest in manifests] == ["faq", "lccc"]
    convert_datasets(config, sources, parallel, workers=3)

    partitions = {split: _read_split(parallel, "faq", split) for split in SPLITS}
    assert partitions == {split: _read_split(serial, "faq", split) for split in SPLITS}
    assert sum(map(len, partitions.values())) == 151
    assert sorted(rows.count("question-17") for rows in partitions.values()) == [0, 0, 2]
    assert manifests[0]["rows_skipped"] == 2


def test_failed_conversion_preserves_existing_and_hides_partial_output(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    output = tmp_path / "output"
    selected = _make_presplit_dataset(sources)
    config = {"datasets": [selected]}
    (sources / "LCCC" / "test.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="test"):
        convert_datasets(config, sources, output)
    assert not (output / "lccc").exists()
    assert not list(output.glob(".convert-*"))

    existing = output / "lccc"
    existing.mkdir()
    marker = existing / "existing.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="lccc"):
        convert_datasets(config, sources, output)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_recursive_split_directories_accept_jsonl_aliases_and_ignore_unsupported_files(tmp_path):
    root = tmp_path / "raw"
    for name in ("source/train/a/b/train.jsonl", "source/val/c/val.ndjson", "source/test/test.jsonl"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"text": path.stem}) + "\n", encoding="utf-8")
    (root / "source/train/a/ignored.md").write_text("ignored", encoding="utf-8")
    (root / "source/train/a/ignored.jsonl.tmp").write_text("ignored", encoding="utf-8")
    config = {"datasets": [{
        "name": "example",
        "path": "source",
        "format": "jsonl",
        "split_files": {"train": "train", "val": "val", "test": "test"},
    }]}

    [manifest] = convert_datasets(config, root, tmp_path / "output")

    assert manifest["rows_read"] == 3
    for split in SPLITS:
        assert _read_split(tmp_path / "output", "example", split) == [split]


def test_bare_split_filenames_are_found_recursively_and_must_be_unique(tmp_path):
    config = {"datasets": [_make_presplit_dataset(tmp_path)]}
    root = tmp_path / "LCCC"
    directory = root / "nested" / "source"
    directory.mkdir(parents=True)
    (root / "train.json").rename(directory / "train.json")
    selected = list(iter_dataset_sources(config, tmp_path))
    assert selected[0][2] == directory / "train.json"

    (root / "nested" / "train.json").touch()
    with pytest.raises(ValueError, match="Multiple files named"):
        list(iter_dataset_sources(config, tmp_path))


def test_recursive_split_sources_reject_overlapping_directories(tmp_path):
    root = tmp_path / "raw"
    (root / "nested").mkdir(parents=True)
    (root / "nested" / "document.txt").write_text("document", encoding="utf-8")
    config = {"datasets": [{
        "name": "example",
        "path": ".",
        "split_files": {"train": ".", "val": "nested", "test": "nested"},
    }]}

    with pytest.raises(ValueError, match="listed more than once"):
        list(iter_dataset_sources(config, root))


@pytest.mark.parametrize("declared_format", [None, "jsonl"])
def test_recursive_dataset_rejects_mixed_formats(tmp_path, declared_format):
    root = tmp_path / "raw"
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    (root / "document.jsonl").write_text('{"text":"document"}\n', encoding="utf-8")
    (nested / "other.txt").write_text("other", encoding="utf-8")
    dataset = {"name": "示例", "path": "."}
    if declared_format is not None:
        dataset["format"] = declared_format

    with pytest.raises(ValueError, match="^示例数据集下，数据类型不统一$"):
        list(iter_dataset_sources({"datasets": [dataset]}, root))


def test_split_files_reject_mixed_formats_even_with_declared_format(tmp_path):
    entry = _make_presplit_dataset(tmp_path)
    entry["split_files"]["test"] = "test.csv"
    entry["format"] = "json"
    (tmp_path / "LCCC" / "test.csv").write_text("text\ndocument\n", encoding="utf-8")
    output = tmp_path / "output"

    with pytest.raises(ValueError, match="^lccc数据集下，数据类型不统一$"):
        convert_datasets({"datasets": [entry]}, tmp_path, output)
    assert not output.exists()
