"""Disk-backed Arrow rows for authenticated Hub task snapshots."""

from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import finalize

import pyarrow as pa


class ArrowRows:
    def __init__(self):
        self._workspace = TemporaryDirectory(prefix="nanochat-arrow-")
        self._path = Path(self._workspace.name) / "rows.arrow"
        self._writer = None
        self._ends = []
        self._schema = None

    def add_parquet(self, parquet):
        schema = parquet.schema_arrow
        if self._writer is None:
            self._schema = schema
            self._writer = pa.ipc.new_file(str(self._path), schema)
        elif not self._schema.equals(schema):
            raise ValueError("task Parquet shards must share an Arrow schema")
        for batch in parquet.iter_batches(batch_size=256):
            if batch.num_rows:
                self._writer.write_batch(batch)
                self._ends.append(len(self) + batch.num_rows)

    def seal(self):
        self._writer.close()
        self._writer = None
        source = pa.OSFile(str(self._path), "r")
        try:
            reader = pa.ipc.open_file(source)
        except BaseException:
            source.close()
            raise
        self._read_batch = lru_cache(maxsize=2)(reader.get_batch)
        self._close = finalize(self, self._cleanup, source, self._workspace)

    @staticmethod
    def _cleanup(source, workspace):
        source.close()
        workspace.cleanup()

    def close(self):
        if hasattr(self, "_close"):
            self._read_batch.cache_clear()
            self._close()
        else:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            self._workspace.cleanup()

    def __len__(self):
        return self._ends[-1] if self._ends else 0

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        ordinal = bisect_right(self._ends, index)
        offset = index - (self._ends[ordinal - 1] if ordinal else 0)
        batch = self._read_batch(ordinal)
        return {name: batch.column(i)[offset].as_py() for i, name in enumerate(batch.schema.names)}
