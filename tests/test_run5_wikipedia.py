"""Verify that Wikipedia's source record becomes one traceable BASE document."""

import json
from pathlib import Path

import pyarrow.parquet as pq

from data.cli import _load_config
from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import audit_split_contamination
from scripts.prepare_run5_wiki import FILENAME, canonical_record


def test_wikipedia_parquet_conversion(tmp_path):
    source = tmp_path / "wiki_canonical"
    source.mkdir()
    with (source / FILENAME).open("w", encoding="utf-8") as stream:
        for index in range(1, 101):
            raw = json.dumps({"completion": f"中文公式 √2，Python。\u0000正文 {'文' * index}{index}",
                              "source": "Wikipedia source metadata"}, ensure_ascii=False).encode()
            row, replaced = canonical_record(raw, index)
            assert replaced == 1
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    config = _load_config(Path("configs/data/wikipedia_zh.yaml"))
    convert_datasets(config, tmp_path, tmp_path / "derived")
    counts = {}
    for split in ("train", "val", "test"):
        for shard in (tmp_path / "derived" / "wikipedia_zh" / split).glob("*.parquet"):
            for row in pq.read_table(shard).to_pylist():
                assert row["text"].startswith("中文公式 √2，Python。")
                assert "\x00" not in row["text"] and "Wikipedia source metadata" not in row["text"]
                assert row["source_document_id"] == f"{FILENAME}:{row['source_position']}"
                assert row["source_document_id"] not in counts
                counts[row["source_document_id"]] = split
    assert len(counts) == 100 and set(counts.values()) == {"train", "val", "test"}
    report = audit_split_contamination(tmp_path / "derived" / "wikipedia_zh")
    assert report["document_audit_available"] and not report["document_cross_split_count"]
