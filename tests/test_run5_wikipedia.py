"""Verify that Wikipedia's source record becomes one traceable BASE document."""

import json
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq

from data.cli import _load_config
from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import _character_shingles, audit_split_contamination, near_duplicate_full_scan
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


def test_near_duplicate_frequency_order_matches_exhaustive_pairs(tmp_path):
    source = tmp_path / "articles"
    source.mkdir()
    common = "中国科学院的研究人员使用可复现的科学方法比较实验数据。" * 3
    config = {"datasets": [{"name": "wiki", "path": "articles", "document_id_field": "id",
                            "split_files": {split: f"{split}.jsonl" for split in ("train", "val", "test")}}]}
    for split, texts in {
        "train": [common + "日期甲", "这是一个无关文档。", common.replace("科学", "统计")],
        "val": [common + "日期乙", common.replace("实验", "调查")],
        "test": [common + "日期丙", "这是另一个短小文档。"],
    }.items():
        (source / f"{split}.jsonl").write_text("".join(
            json.dumps({"id": f"{split}-{i}", "text": text}, ensure_ascii=False) + "\n"
            for i, text in enumerate(texts)), encoding="utf-8")
    convert_datasets(config, tmp_path, tmp_path / "derived")
    dataset = tmp_path / "derived/wiki"
    scan = near_duplicate_full_scan(dataset, threshold=.85)
    documents = [(split, row["sample_id"], _character_shingles(row["text"]))
                 for split in ("train", "val", "test")
                 for row in pq.read_table(dataset / split).to_pylist()]
    expected = {frozenset((left[1], right[1])) for left, right in combinations(documents, 2)
                if left[0] != right[0] and len(left[2] & right[2]) / len(left[2] | right[2]) >= .85}
    records = map(json.loads, (dataset / "near_duplicate_review.jsonl").read_text().splitlines())
    found = {frozenset((row["first_sample_id"], row["second_sample_id"])) for row in records}
    assert expected and found == expected
    assert scan["compared_documents"] == len(documents) and not scan["review_truncated"]
