import json

import pytest

from data.base.prepare_pretrain_data import main as prepare_base
from data.parquet_records import record_schema, write_records
from nanochat.data_quality.data_integrity import validate_pretrain_text_parquet_manifest
from nanochat.data_quality.multidomain import require_held_out_split
from tasks.local_sft import LocalSFT
from tasks.sft.sft_audit import build_audit_report_from_sources


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def base_args(train, val, output):
    return ["--train-input", str(train), "--val-input", str(val), "--output-dir", str(output)]


def test_base_blocks_different_passages_from_one_article(tmp_path):
    train = write_jsonl(tmp_path / "train.jsonl", [
        {"text": "First passage.", "metadata": {"source_group_ids": ["article-a", "article-b"]}},
    ])
    val = write_jsonl(tmp_path / "val.jsonl", [
        {"text": "Another topic from the same article.", "source_group_id": "article-b"},
    ])
    output = tmp_path / "parquet"
    with pytest.raises(ValueError, match="article overlaps train and validation"):
        prepare_base(base_args(train, val, output))
    assert not output.exists()


def test_base_chunk_lineage_and_sidecar_authentication(tmp_path):
    train = tmp_path / "train.txt"
    val = tmp_path / "val.txt"
    train.write_text("A long introduction.\nFurther details about the subject.\n", encoding="utf-8")
    val.write_text("Validation text with unrelated content.\n", encoding="utf-8")
    output = tmp_path / "parquet"
    assert prepare_base([*base_args(train, val, output), "--txt-mode", "line"]) == 0
    identity = validate_pretrain_text_parquet_manifest(output)
    assert identity["article_isolation"]["formal_training_allowed"]
    manifest = json.loads((output / "manifest.json").read_bytes())
    sidecar = output / next(s["filename"] for s in manifest["article_isolation"]["sidecars"] if s["split"] == "train")
    rows = [json.loads(line) for line in sidecar.read_text().splitlines()]
    assert [row["row"] for row in rows] == [0, 1]
    assert rows[0]["metadata"] == rows[1]["metadata"]
    rows[0]["source"] = "tampered"
    write_jsonl(sidecar, rows)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        validate_pretrain_text_parquet_manifest(output)
    write_jsonl(sidecar, rows[:1])
    with pytest.raises(ValueError, match="row count"):
        validate_pretrain_text_parquet_manifest(output)


def test_sft_parquet_preserves_source_and_audit_blocks_same_article(tmp_path):
    def row(prompt, metadata):
        return {
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": "An answer."}],
            "metadata": metadata,
        }

    train_row = row("Explain the first section.", {"source_group_id": "article-a", "trace": "derived"})
    val_row = row("Describe another section.", {"parent_document_ids": ["article-a"]})
    train = tmp_path / "train.parquet"
    write_records(train, [train_row], stage="sft")
    val = write_jsonl(tmp_path / "val.jsonl", [val_row])
    assert LocalSFT(train).rows[0]["metadata"] == train_row["metadata"]
    audit = build_audit_report_from_sources([(train, "auto")], val_sources=[(val, "auto")])
    assert not audit["ok"]
    assert audit["article_isolation"]["conflicts"][0]["identity"] == "article-a"


def test_rl_blocks_full_article_hash_and_missing_lineage():
    digest = "7" * 64
    train = [{"id": "train", "prompt": "First question", "metadata": {"source_article_sha256": digest}}]
    val = [{"id": "val", "prompt": "Different question", "metadata": {"source_article_sha256": f"sha256:{digest}"}}]
    with pytest.raises(ValueError, match="article_overlap=1"):
        require_held_out_split(train, val, require_lineage=True)
    val[0]["metadata"] = {}
    with pytest.raises(ValueError, match="article lineage missing"):
        require_held_out_split(train, val, require_lineage=True)


def test_sft_v1_remains_readable_and_reports_missing_lineage(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    row = {
        "messages": [{"role": "user", "content": "Question?"}, {"role": "assistant", "content": "Answer."}],
    }
    old = tmp_path / "legacy.parquet"
    pq.write_table(pa.Table.from_pylist([row], schema=record_schema("sft", legacy=True)), old)
    assert LocalSFT(old).rows[0] == row
    val = write_jsonl(tmp_path / "val.jsonl", [
        {"prompt": "Unrelated question?", "completion": "Response.", "source_group_id": "val-article"},
    ])
    report = build_audit_report_from_sources([(old, "auto")], val_sources=[(val, "auto")])
    assert report["article_isolation"]["missing_lineage"] == {"train": 1, "val": 0}
    assert not report["article_isolation"]["formal_training_allowed"]


def test_base_matches_normalized_full_txt_article_across_paths(tmp_path):
    train = tmp_path / "train.txt"
    val = tmp_path / "val.txt"
    train.write_bytes("Café\r\nSecond paragraph".encode())
    val.write_bytes("Cafe\u0301\nSecond paragraph".encode())
    with pytest.raises(ValueError, match="article overlaps train and validation"):
        prepare_base(base_args(train, val, tmp_path / "parquet"))


def test_catalog_reports_same_article_even_with_distinct_document_ids(tmp_path):
    from nanochat.data_quality.data_catalog import CatalogSource, build_data_catalog

    rows = [
        {"id": "a", "text": "The first article passage.", "split": "train",
         "metadata": {"source_group_id": "shared"}},
        {"id": "b", "text": "Independent wording for another passage.", "split": "val",
         "metadata": {"source_group_id": "shared"}},
    ]
    for row in rows:
        row.update(license="CC0-1.0", provenance="fixture", language="en", domain="prose")
    path = write_jsonl(tmp_path / "catalog.jsonl", rows)
    catalog = build_data_catalog([CatalogSource(path, path.name)])
    manifest = catalog["training_manifest"]
    assert not manifest["formal_training_allowed"]
    assert any(issue["code"] == "cross_split_source_group" for issue in manifest["blocking_issues"])
    assert catalog["documents"][1]["metadata"] == rows[1]["metadata"]


def test_pipeline_audit_blocks_base_train_article_in_sft_validation(tmp_path, capsys):
    from scripts.evaluation.article_isolation import main

    train = write_jsonl(tmp_path / "base-train.jsonl", [
        {"text": "The first original article.", "source_group_id": "article-a"},
    ])
    val = write_jsonl(tmp_path / "base-val.jsonl", [
        {"text": "Unrelated validation article.", "source_group_id": "article-b"},
    ])
    base = tmp_path / "parquet"
    assert prepare_base(base_args(train, val, base)) == 0
    capsys.readouterr()
    sft_val = write_jsonl(tmp_path / "dialogues.jsonl", [
        {"prompt": "A new question?", "completion": "An answer.", "source_group_id": "article-a"},
    ])
    assert main(["--base-dir", str(base), "--sft-val", str(sft_val)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "blocked"
    assert any(item["identity"] == "article-a" for item in report["conflicts"])
