from contextlib import closing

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


def _trace_reads(monkeypatch, *, fail=False):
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

        def iter_batches(self, *args, **kwargs):
            reads.append(kwargs.get("row_groups"))
            for index, batch in enumerate(self.inner.iter_batches(*args, **kwargs)):
                if fail and index == 1:
                    raise OSError("injected metadata read failure")
                yield batch

    monkeypatch.setattr(dataloader.pq, "ParquetFile", Traced)
    return reads


def test_large_python_metadata_stays_compact_and_is_decoded_once(tmp_path, monkeypatch):
    path = tmp_path / "large.parquet"
    _write(path, 65536)
    reads = _trace_reads(monkeypatch)
    monkeypatch.setattr(dataloader.tempfile, "TemporaryFile",
                        lambda *args, **kwargs: pytest.fail("compact metadata should not spill"))
    with closing(dataloader._RowGroupProvenanceCache([path])) as cache:
        for row in (0, 65535, 23456, 3, 10000, 0, 40000, 1):
            assert cache.get(0, 0, row) == {
                "sample_id": f"{row:064x}", "source_id": "dataset", "domain": "general",
            }
        assert reads == [[0]]
        assert 0 < cache.current_bytes <= cache.max_bytes
        assert isinstance(cache.entries[(0, 0)][0], pa.Table)


def test_oversized_metadata_spills_once_and_closes_on_eviction(tmp_path, monkeypatch):
    path = tmp_path / "groups.parquet"
    _write(path, 2050, group_size=1025)
    reads = _trace_reads(monkeypatch)
    with closing(dataloader._RowGroupProvenanceCache([path], max_bytes=1024, max_groups=1)) as cache:
        for row in (0, 1024, 512, 256, 1000):
            assert cache.get(0, 0, row)["sample_id"] == f"{row:064x}"
        first = cache.entries[(0, 0)][0]
        assert isinstance(first, dataloader._SpilledProvenance)
        assert not first.stream.closed
        assert cache.current_bytes == 0
        assert cache.get(0, 1, 1024)["sample_id"] == f"{2049:064x}"
        assert first.stream.closed
        second = cache.entries[(0, 1)][0]
        assert reads == [[0], [1]]
    assert second.stream.closed


def test_spill_fixed_batches_preserve_arbitrary_input_batch_boundaries():
    table = pa.table({"sample_id": [f"id{row}" for row in range(700)]})
    with closing(dataloader._SpilledProvenance(table.schema)) as spill:
        start = 0
        for count in (3, 257, 2, 438):
            spill.append(table.slice(start, count).to_batches()[0])
            start += count
        spill.finish()
        for row in (0, 2, 255, 256, 511, 512, 699):
            assert spill.row(row) == {"sample_id": f"id{row}"}


def test_spill_read_failure_closes_temporary_file(tmp_path, monkeypatch):
    path = tmp_path / "broken.parquet"
    _write(path)
    _trace_reads(monkeypatch, fail=True)
    streams = []
    original = dataloader.tempfile.TemporaryFile

    def opened(*args, **kwargs):
        stream = original(*args, **kwargs)
        streams.append(stream)
        return stream

    monkeypatch.setattr(dataloader.tempfile, "TemporaryFile", opened)
    with closing(dataloader._RowGroupProvenanceCache([path], max_bytes=1)) as cache:
        with pytest.raises(OSError, match="injected"):
            cache.get(0, 0, 0)
    assert len(streams) == 1 and streams[0].closed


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


def test_loader_close_closes_provenance_spill(tmp_path, monkeypatch):
    split = tmp_path / "val"
    split.mkdir()
    _write(split / "data.parquet")
    instances = []
    original = dataloader._RowGroupProvenanceCache

    class SmallCache(original):
        def __init__(self, paths):
            super().__init__(paths, max_bytes=1)
            instances.append(self)

    class Tokenizer:
        def get_bos_token_id(self):
            return 0

        def encode(self, texts, **kwargs):
            return [[0, 1] for _ in texts]

    monkeypatch.setattr(dataloader, "_RowGroupProvenanceCache", SmallCache)
    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
        Tokenizer(), 1, 8, "val", device="cpu", data_dir=tmp_path,
        buffer_size=4, tokenizer_batch_size=4, track_packed_refs=True,
    )
    next(loader)
    entry = next(iter(instances[0].entries.values()))[0]
    assert not entry.stream.closed
    loader.close()
    assert entry.stream.closed
