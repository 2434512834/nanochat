"""Read Parquet in bounded batches, preserving Arrow-converted Python values."""

from pathlib import Path
from typing import Any, Iterator, Mapping

from . import ReaderItem


def read_parquet(path: Path, source: Mapping[str, Any], batch_size: int) -> Iterator[ReaderItem]:
    import pyarrow
    from pyarrow import parquet

    columns = source.get('columns')
    if columns is not None and (
        not isinstance(columns, (tuple, list))
        or not columns
        or any(not isinstance(name, str) or not name for name in columns)
        or len(set(columns)) != len(columns)
    ):
        raise ValueError('Parquet columns must contain distinct, non-empty names')

    position = None
    try:
        with path.open('rb') as stream:
            parquet_file = parquet.ParquetFile(stream)
            names = parquet_file.schema_arrow.names
            if columns is not None and any(name not in names for name in columns):
                yield ReaderItem(None, error='Parquet projection includes a missing column')
                return
            if len(names) != len(set(names)):
                yield ReaderItem(None, error='Parquet contains duplicate top-level column names')
                return
            position = 1
            for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
                try:
                    records = batch.to_pylist()
                except (OverflowError, ValueError):
                    for offset in range(batch.num_rows):
                        try:
                            record, = batch.slice(offset, 1).to_pylist()
                        except (OverflowError, ValueError):
                            yield ReaderItem(position + offset, error='Parquet row cannot be converted to Python')
                        else:
                            yield ReaderItem(position + offset, record)
                else:
                    for offset, record in enumerate(records):
                        yield ReaderItem(position + offset, record)
                position += batch.num_rows
    except (pyarrow.ArrowException, OSError):
        yield ReaderItem(position, error='Could not read Parquet metadata or data')
