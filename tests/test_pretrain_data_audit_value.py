import pyarrow as pa
import pyarrow.parquet as pq

from scripts.evaluation.pretrain_data_audit import audit_split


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
