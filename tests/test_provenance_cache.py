from contextlib import closing
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat import dataloader


def _write(path, rows=1025, group_size=None):
    table = pa.table({
        "text": ["1"] * rows,
        "sample_id": [f"{row:064x}" for row in range(rows)],
        "source_id": ["dataset"] * rows, "domain": ["general"] * rows,
    })
    pq.write_table(table, path, row_group_size=group_size or rows)


def _trace_reads(monkeypatch):
    original = pq.ParquetFile
    reads = []

    class Traced:
        def __init__(self, *args, **kwargs):
            self.inner = original(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.inner.close()

        def read_row_group(self, group, **kwargs):
            reads.append([group])
            return self.inner.read_row_group(group, **kwargs)

    monkeypatch.setattr(dataloader.pq, "ParquetFile", Traced)
    return reads


def test_large_python_metadata_stays_compact_and_is_decoded_once(tmp_path, monkeypatch):
    path = tmp_path / "large.parquet"
    _write(path, 65536)
    reads = _trace_reads(monkeypatch)
    monkeypatch.setattr(tempfile, "TemporaryFile",
                        lambda *args, **kwargs: pytest.fail("compact metadata should not spill"))
    with closing(dataloader._RowGroupProvenanceCache([path])) as cache:
        for row in (0, 65535, 23456, 3, 10000, 0, 40000, 1):
            assert cache.get(0, 0, row) == {
                "sample_id": f"{row:064x}", "source_id": "dataset", "domain": "general",
            }
        assert reads == [[0]]
        assert 0 < cache.current_bytes <= cache.max_bytes
        assert isinstance(cache.entries[(0, 0)][0], pa.Table)


def test_provenance_cache_rejects_mutated_source(tmp_path):
    path = tmp_path / "source.parquet"
    _write(path, 3)
    with closing(dataloader._RowGroupProvenanceCache([path])) as cache:
        assert cache.get(0, 0, 0)["sample_id"] == f"{0:064x}"
        incoming = path.with_suffix(".incoming")
        incoming.write_bytes(path.read_bytes())
        incoming.replace(path)
        with pytest.raises(dataloader.DatasetChangedError):
            cache.get(0, 0, 1)


def test_oversized_group_does_not_persist(tmp_path):
    path = tmp_path / "large.parquet"
    _write(path)
    with closing(dataloader._RowGroupProvenanceCache([path], max_bytes=1)) as cache:
        assert cache.get(0, 0, 100)["sample_id"] == f"{100:064x}"
        assert not cache.entries
