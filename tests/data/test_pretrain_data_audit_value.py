import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat import fingerprints
from nanochat.data_quality.data_integrity import pin_audited_raw_parquet_files
from tasks.base.pretrain_data_audit import audit_split, build_audit_report, fingerprint_parquet_files
from tasks.p0_contract import load_verified_data_audit_snapshot


@pytest.fixture
def declared_corpus(tmp_path):
    (tmp_path / "splits.json").write_text(json.dumps({
        "train": ["shard_00000.parquet"],
        "val": ["shard_00001.parquet"],
    }), encoding="utf-8")
    return tmp_path


def test_full_unicode_audit_blocks_existing_parquet_and_rejects_old_policy(declared_corpus):
    tmp_path = declared_corpus
    pq.write_table(
        pa.table({"text": ["中文" + "\u200b" * 100, "a\u202e", "👩\u200d💻"]}),
        tmp_path / "shard_00000.parquet",
    )
    pq.write_table(
        pa.table({"text": ["Validation with independent text."]}),
        tmp_path / "shard_00001.parquet",
    )
    report = build_audit_report(
        tmp_path, max_train_shards=0, max_row_groups_per_shard=0,
        max_docs_per_split=0, max_similarity_docs_per_split=0, allow_partial_corpus=True,
    )
    assert report["audit_scope"]["integrity_full_scan"]
    assert not report["ok"]
    assert not report["tokenizer_training_eligible"]
    split = report["train"]
    assert split["quality_gate"]["unicode_format_control_blocked_docs"] == 2
    controls = split["unicode_format_controls"]
    assert controls["documents"] == 3
    assert controls["total_findings"] == 102
    assert controls["counts_by_codepoint"] == {"U+200B": 100, "U+200D": 1, "U+202E": 1}
    assert controls["examples"][0]["row_group"] == controls["examples"][0]["row"] == 0
    assert any(item["codepoint"] == "U+202E" and item["row"] == 1 for item in controls["examples"])
    assert len(controls["examples"]) < controls["total_findings"]

    path = tmp_path / "audit.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="data audit has blocking issues"):
        load_verified_data_audit_snapshot(path, require_p0=True)


def test_parquet_audit_blocks_medium_pii(declared_corpus):
    tmp_path = declared_corpus
    path = tmp_path / "shard_00000.parquet"
    pq.write_table(pa.table({"text": ["Contact test@example.com", "Independent clean text."]}), path)
    pq.write_table(
        pa.table({"text": ["Validation with independent text."]}),
        tmp_path / "shard_00001.parquet",
    )
    report = build_audit_report(
        tmp_path, max_train_shards=0, max_row_groups_per_shard=0,
        max_docs_per_split=0, max_similarity_docs_per_split=0, allow_partial_corpus=True,
    )
    assert not report["ok"]
    split = report["train"]
    assert split["content_safety"]["high_risk_docs"] == 0
    assert split["quality_gate"]["content_safety_additional_pii_docs"] == 1


def test_old_unicode_policy_rejected_even_with_a_valid_report_fingerprint(declared_corpus):
    tmp_path = declared_corpus
    pq.write_table(pa.table({"text": ["明天出发去图书馆。"]}), tmp_path / "shard_00000.parquet")
    pq.write_table(pa.table({"text": ["Validation with independent text."]}), tmp_path / "shard_00001.parquet")
    report = build_audit_report(
        tmp_path, max_train_shards=0, max_row_groups_per_shard=0,
        max_docs_per_split=0, max_similarity_docs_per_split=0, allow_partial_corpus=True,
    )
    assert report["ok"]
    report["p0_eligible"] = False
    report["report_fingerprint"] = fingerprints.canonical_report_fingerprint(report)
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    load_verified_data_audit_snapshot(path, require_p0=False)
    report["audit_policy"]["schema"] = "nanochat.pretrain_data_audit_policy.v1"
    report["report_fingerprint"] = fingerprints.canonical_report_fingerprint(report)
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=r"audit_policy\.schema"):
        load_verified_data_audit_snapshot(path, require_p0=False)


def test_parquet_fingerprint_reads_each_file_once(tmp_path, monkeypatch):
    path = tmp_path / "shard_00000.parquet"
    pq.write_table(pa.table({"text": ["one"]}), path)
    splits = {path.name: "train"}
    expected = fingerprints.content_file_set_fingerprint([path], root=tmp_path, splits=splits)
    original = fingerprints._stable_file_snapshot
    reads = []

    def tracked_hash(file):
        reads.append(file)
        return original(file)

    monkeypatch.setattr(fingerprints, "_stable_file_snapshot", tracked_hash)
    actual, entries = fingerprint_parquet_files([path], root=tmp_path, splits=splits)
    assert actual == expected
    assert len(entries) == len(reads) == 1
    pq.write_table(pa.table({"text": ["two"]}), path)
    assert fingerprint_parquet_files([path], root=tmp_path, splits=splits)[0] != actual


def test_pinned_corpus_requires_explicit_paths_and_rejects_reassignment(tmp_path):
    train = tmp_path / "shard_06542.parquet"
    val = tmp_path / "shard_00000.parquet"
    for path in (train, val):
        pq.write_table(pa.table({"text": [path.stem]}), path)
    fingerprint, entries = fingerprint_parquet_files(
        [train, val], root=tmp_path, splits={train.name: "train", val.name: "val"},
    )
    with pytest.raises(ValueError, match="Explicit train and val shard paths"):
        pin_audited_raw_parquet_files(tmp_path, entries, fingerprint)
    split_file = tmp_path / "splits.json"
    split_file.write_text(json.dumps({"train": [train.name], "val": [val.name]}), encoding="utf-8")
    frozen = pin_audited_raw_parquet_files(tmp_path, entries, fingerprint)
    assert frozen["split_paths"] == {"train": (str(train),), "val": (str(val),)}
    split_file.write_text(json.dumps({"train": [val.name], "val": [train.name]}), encoding="utf-8")
    with pytest.raises(ValueError, match="paths differ from the P0 data audit"):
        pin_audited_raw_parquet_files(tmp_path, entries, fingerprint)


def test_normalized_duplicate_check_preserves_code_string_whitespace(tmp_path):
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ['print("a  b")', 'print("a b")']}), path)
    report = audit_split(
        "train", [path], max_shards=1, max_row_groups_per_shard=1,
        max_docs=2, max_similarity_docs=0,
    )
    assert report["normalized_duplicate_count"] == 0


def test_audit_reports_token_weighted_content_shares(tmp_path):
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["中文", "English"]}), path)

    class Tokenizer:
        def encode(self, text):
            return list(range(len(text)))

    report = audit_split(
        "train", [path], max_shards=1, max_row_groups_per_shard=1,
        max_docs=2, max_similarity_docs=0, tokenizer=Tokenizer(),
    )["tokenizer_compression"]
    assert report["tokens_by_content"] == {"zh": 2, "en": 7}
    assert report["token_share_by_content"]["zh"] == 2 / 9

def test_audit_split_reports_data_value_signals(tmp_path):
    path = tmp_path / "sample.parquet"
    table = pa.Table.from_pydict(
        {
            "text": [
                "# Title\n\n- item one\n- item two\n\nThis document keeps useful structure.",
                "def add(a, b):\n    return a + b\n",
                "\n".join(["点击这里了解更多"] * 8),
            ]
        }
    )
    pq.write_table(table, path)
    exact_index_dir = tmp_path / "exact-index"
    exact_index_dir.mkdir()

    report = audit_split(
        "train",
        [path],
        max_shards=1,
        max_row_groups_per_shard=1,
        max_docs=3,
        max_similarity_docs=0,
        exact_index_dir=exact_index_dir,
    )

    data_value = report["data_value"]
    assert data_value["heuristic_contract"] == "diagnostic_only_not_a_measured_model_quality_gain"
    assert data_value["structured_docs"] >= 1
    assert data_value["code_like_docs"] >= 1
    assert data_value["low_value_flags"]["repeated_line_template"] >= 1
    assert data_value["examples"]
