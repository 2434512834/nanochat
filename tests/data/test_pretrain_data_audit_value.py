import pyarrow as pa
import pyarrow.parquet as pq

from nanochat import fingerprints
from scripts.evaluation.pretrain_data_audit import audit_split, fingerprint_parquet_files


def test_parquet_fingerprint_reads_each_file_once(tmp_path, monkeypatch):
    path = tmp_path / "shard_00000.parquet"
    pq.write_table(pa.table({"text": ["one"]}), path)
    expected = fingerprints.content_file_set_fingerprint([path], root=tmp_path)
    original = fingerprints._stable_file_snapshot
    reads = []

    def tracked_hash(file):
        reads.append(file)
        return original(file)

    monkeypatch.setattr(fingerprints, "_stable_file_snapshot", tracked_hash)
    actual, entries = fingerprint_parquet_files([path], root=tmp_path)
    assert actual == expected
    assert len(entries) == len(reads) == 1
    pq.write_table(pa.table({"text": ["two"]}), path)
    assert fingerprint_parquet_files([path], root=tmp_path)[0] != actual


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
