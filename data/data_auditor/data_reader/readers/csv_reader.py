"""Read CSV rows with their physical starting lines."""

import csv
from threading import Lock
from typing import Any, Iterator, Mapping, TextIO

from . import ReaderItem, has_undecoded_bytes


_FIELD_SIZE_LOCK = Lock()
# The Python 3.10 CSV extension uses a C long for this setting.
_LARGE_FIELD_LIMIT = 2**31 - 1


def _read_row(reader):
    # The limit is shared by all CSV readers in this process. Restore it before
    # yielding a record to the caller or allowing another auditor read.
    with _FIELD_SIZE_LOCK:
        previous = csv.field_size_limit()
        csv.field_size_limit(max(previous, _LARGE_FIELD_LIMIT))
        try:
            return next(reader, None)
        finally:
            csv.field_size_limit(previous)


def read_csv(stream: TextIO, source: Mapping[str, Any]) -> Iterator[ReaderItem]:
    delimiter = _character_option(source, 'delimiter', ',')
    quotechar = _character_option(source, 'quotechar', '"')
    if delimiter == quotechar:
        raise ValueError('CSV delimiter and quotechar must differ')

    names = source.get('column_names')
    if names is not None and (not isinstance(names, (list, tuple)) or not _valid_names(names)):
        raise ValueError('column_names must contain distinct, non-empty strings')
    has_header = source.get('has_header', names is None)
    if not isinstance(has_header, bool):
        raise ValueError('has_header must be a boolean')
    if not has_header and names is None:
        raise ValueError('column_names are required for CSV files without headers')

    # A strict parser error at EOF means a quoted field consumed the remaining
    # physical lines. There is no reliable next record boundary in that case.
    exhausted = False

    def lines():
        nonlocal exhausted
        # Do not forward close() to a caller-owned stream during sampling.
        for line in stream:  # noqa: UP028
            yield line
        exhausted = True

    reader = csv.reader(lines(), delimiter=delimiter, quotechar=quotechar, strict=True)
    if has_header:
        try:
            header = _read_row(reader)
        except csv.Error:
            yield ReaderItem(None, error='Invalid CSV header')
            return
        if header is None:
            return
        if any(has_undecoded_bytes(cell) for cell in header):
            yield ReaderItem(None, error='Invalid text encoding in CSV header')
            return
        if names is None:
            if not _valid_names(header):
                yield ReaderItem(None, error='CSV header contains an empty or duplicate column name')
                return
            names = header
        elif len(header) != len(names):
            yield ReaderItem(None, error='CSV header column count does not match column_names')
            return

    while True:
        line_number = reader.line_num + 1
        try:
            row = _read_row(reader)
        except csv.Error:
            if exhausted:
                yield ReaderItem(None, error=f'CSV row starting at line {line_number} has an unterminated field')
                return
            yield ReaderItem(line_number, error='Invalid CSV row')
            if reader.line_num < line_number:
                return
            continue
        if row is None:
            return
        if any(has_undecoded_bytes(cell) for cell in row):
            yield ReaderItem(line_number, error='Invalid text encoding in CSV row')
        elif len(row) != len(names):
            yield ReaderItem(line_number, row, 'CSV row column count does not match the header')
        else:
            yield ReaderItem(line_number, dict(zip(names, row)))


def _valid_names(names) -> bool:
    return bool(names) and all(isinstance(name, str) and name.strip() for name in names) and len(set(names)) == len(names)


def _character_option(source: Mapping[str, Any], key: str, default: str) -> str:
    value = source.get(key, default)
    if not isinstance(value, str) or len(value) != 1 or value in '\r\n\x00':
        raise ValueError(f'CSV {key} must be one character other than a newline or NUL')
    return value
