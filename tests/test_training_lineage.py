import json

import pytest

from data.parquet.convert_to_parquet import convert_datasets
from data.parquet.quality import near_duplicate_full_scan, raw_hash, sha256_file
from nanochat.checkpoint_manager import tokenizer_sha256
from scripts.verify_training_lineage import main
from test_checkpoint_manager import make_tokenizer


def test_lineage_binds_sources_tokenizer_and_sealed_data(tmp_path):
    dataset_id = "fixture"
    source = tmp_path / "source"
    source.mkdir()
    records = {"train": "bluebirds", "val": "waterfall", "test": "gold dunes"}
    source_info = {}
    for split, text in records.items():
        name = f"{split}.jsonl"
        (source / name).write_text(json.dumps({"text": text, "group": split}) + "\n")
        source_info[name] = {"origin": f"synthetic/{split}", "version": "1", "license": "CC0-1.0"}
    settings = {"datasets": [{"name": dataset_id, "path": "source", "group_field": "group",
                              "split_files": {split: f"{split}.jsonl" for split in records}}]}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(settings))
    convert_datasets(settings, tmp_path, tmp_path / "output")
    dataset = tmp_path / "output" / dataset_id
    near_duplicate_full_scan(dataset, threshold=.56, max_docs=3)

    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    tokenizer = make_tokenizer()
    tokenizer.save(tokenizer_dir)
    suite = tmp_path / "sealed.jsonl"
    case = dict(id="sealed-item", domain="fixture", slice="unseen", metric="exact", answer="answer",
                messages=[{"role": "user", "content": "sealed prompt"}], source_hashes=[raw_hash("sealed source")])
    suite.write_text(json.dumps(case) + "\n")
    evidence = tmp_path / "evidence.json"
    declared = dict(schema_version=1, dataset_id=dataset_id, sources=source_info, processing_commit="a" * 40,
                    processed_at="2026-01-01T00:00:00+00:00", preserve_turns=False, parent_manifest=None,
                    tokenizer_sha256=tokenizer_sha256(tokenizer),
                    sealed_suite=dict(path=suite.name, sha256=sha256_file(suite)))
    evidence.write_text(json.dumps(declared))
    args = ["--dataset-dir", str(dataset), "--source-root", str(tmp_path), "--config", str(config_path),
            "--tokenizer-dir", str(tokenizer_dir), "--evidence", str(evidence)]
    output = tmp_path / "lineage.json"
    assert main([*args, "--output", str(output)]) == 0
    proof = json.loads(output.read_text())
    assert proof["tokens_without_boundaries"] == {key: len(tokenizer.encode(text)) for key, text in records.items()}
    assert {item["source_file"]: item["rows"] for item in proof["sources"]} == {
        f"{split}.jsonl": 1 for split in records
    }
    assert proof["split_audit"]["status"] == "pass"
    assert proof["sealed_exact_overlap"]["unseen_cases_checked"] == 1

    with pytest.raises(SystemExit):
        main([*args, "--output", str(output)])
    assert json.loads(output.read_text()) == proof
    rejected = tmp_path / "rejected.json"
    manifest_path = dataset / "manifest.json"
    original = manifest_path.read_bytes()
    forged = json.loads(original)
    forged["files"][0]["rows_read"] += 1
    forged["rows_read"] += 1
    manifest_path.write_text(json.dumps(forged))
    with pytest.raises(SystemExit):
        main([*args, "--output", str(rejected)])
    assert not rejected.exists()
    manifest_path.write_bytes(original)

    for field, value in (("tokenizer_sha256", "b" * 64), ("sources", {})):
        evidence.write_text(json.dumps({**declared, field: value}))
        with pytest.raises(SystemExit):
            main([*args, "--output", str(rejected)])
        assert not rejected.exists()

    case["source_hashes"] = [raw_hash(records["train"])]
    suite.write_text(json.dumps(case) + "\n")
    evidence.write_text(json.dumps({**declared, "sealed_suite": {"path": suite.name, "sha256": sha256_file(suite)}}))
    with pytest.raises(SystemExit):
        main([*args, "--output", str(rejected)])
    assert not rejected.exists()

    evidence.write_text(json.dumps(declared))
    (source / "train.jsonl").write_text('{"text":"changed","group":"train"}\n')
    with pytest.raises(SystemExit):
        main([*args, "--output", str(rejected)])
    assert not rejected.exists()
