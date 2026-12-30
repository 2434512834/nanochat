"""Bind long-document resource inputs to their admitted source shards."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scripts import accept_real_long_context as long_run


def test_real_document_plan_binds_source_bytes(tmp_path):
    for split, text in (("train", "A continuous training document."), ("val", "An independent article.")):
        directory = tmp_path / split
        directory.mkdir()
        pq.write_table(pa.table({"text": [text]}), directory / "source.parquet")
    train = tmp_path / "train/source.parquet"
    root, first = long_run._dataset_paths(tmp_path)
    assert root == tmp_path and first == long_run._dataset_paths(None, train)[1]
    assert first["train"]["sha256"] != first["val"]["sha256"]
    pq.write_table(pa.table({"text": ["A changed training document."]}), train)
    _, second = long_run._dataset_paths(tmp_path)
    assert first["train"]["sha256"] != second["train"]["sha256"]
    assert first["val"] == second["val"]
    pq.write_table(pa.table({"text": ["first", "second"]}), train)
    with pytest.raises(ValueError, match="one source row"):
        long_run._dataset_paths(tmp_path)
