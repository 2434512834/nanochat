"""Streaming readers shared by the raw-data preparation stages."""

import csv
import gzip
import io
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile

from nanochat.fingerprints import strict_json_loads

STRUCTURED_SUFFIXES = (".json", ".jsonl", ".jsonl.gz", ".csv", ".parquet")
JSON_WRAPPERS = ("data", "train", "examples", "rows")
_SPACE = b" \t\r\n"
_MARKS = re.compile(rb'["\\{}\[\],:]')


def unique_json_wrapper(record, *, source):
    keys = [key for key in JSON_WRAPPERS if isinstance(record.get(key), list)]
    if len(keys) > 1:
        raise ValueError(f"{source}: ambiguous JSON dataset wrappers {keys}; keep exactly one wrapper field")
    return keys[0] if keys else None


def iter_parquet_rows(parquet):
    for batch in parquet.iter_batches(batch_size=256):
        yield from batch.to_pylist()


@contextmanager
def open_jsonl(path, raw=None):
    if raw is None:
        with Path(path).open("rb") as handle, open_jsonl(path, handle) as lines:
            yield lines
    elif str(path).lower().endswith(".gz"):
        with gzip.GzipFile(fileobj=raw) as lines:
            yield lines
    else:
        yield raw


def iter_table_rows(path, *, raw=None):
    """Yield one-indexed locations and rows from CSV or Parquet."""
    if str(path).lower().endswith(".parquet"):
        import pyarrow.parquet as pq

        with pq.ParquetFile(raw if raw is not None else path) as parquet:
            yield from enumerate(iter_parquet_rows(parquet), 1)
        return
    if raw is None:
        with Path(path).open("rb") as handle:
            yield from iter_table_rows(path, raw=handle)
        return
    handle = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
    try:
        reader = csv.DictReader(handle, strict=True)
        try:
            fields = reader.fieldnames
            if not fields or any(not field for field in fields) or len(set(fields)) != len(fields):
                raise ValueError(f"{path}: expected unique, nonempty CSV column names")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}:{reader.line_num}: CSV row does not match header")
                yield reader.line_num, row
        except csv.Error as exc:
            raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    finally:
        handle.detach()


class _JSONStream:
    """Frame raw JSON values while leaving validation to the strict decoder."""

    def __init__(self, handle, source):
        self.handle = handle
        self.source = source
        self.chunk = handle.read(65536).removeprefix(b"\xef\xbb\xbf")
        self.pos = 0

    def _fill(self):
        self.chunk = self.handle.read(65536)
        self.pos = 0

    def peek(self):
        while True:
            while self.pos < len(self.chunk) and self.chunk[self.pos] in _SPACE:
                self.pos += 1
            if self.pos < len(self.chunk):
                return self.chunk[self.pos:self.pos + 1]
            if not self.chunk:
                return b""
            self._fill()

    def take(self, mark):
        if self.peek() != mark:
            raise ValueError(f"{self.source}: expected JSON delimiter {mark!r}")
        self.pos += 1

    def value(self, stops):
        pieces = []
        nesting = []
        quoted = False
        escape_at = -1
        while self.chunk:
            for match in _MARKS.finditer(self.chunk, self.pos):
                offset, mark = match.start(), match[0]
                if quoted:
                    if offset != escape_at:
                        if mark == b'"':
                            quoted = False
                        elif mark == b"\\":
                            escape_at = offset + 1
                    continue
                if not nesting and mark in stops:
                    pieces.append(self.chunk[self.pos:offset])
                    self.pos = offset
                    return b"".join(pieces)
                if mark == b'"':
                    quoted = True
                elif mark in (b"[", b"{"):
                    nesting.append(b"]" if mark == b"[" else b"}")
                elif mark in (b"]", b"}"):
                    if not nesting or nesting.pop() != mark:
                        raise ValueError(f"{self.source}: mismatched JSON delimiter")
            pieces.append(self.chunk[self.pos:])
            escape_at -= len(self.chunk)
            self._fill()
        return b"".join(pieces)

    def array(self):
        self.take(b"[")
        if self.peek() != b"]":
            while True:
                yield self.value((b",", b"]"))
                if self.peek() == b"]":
                    break
                self.take(b",")
        self.take(b"]")

    def finish(self):
        if self.peek():
            raise ValueError(f"{self.source}: trailing data after JSON value")


def iter_json_rows(handle, source, *, wrappers=(), select_wrapper=None, group_strings=False):
    """Read arrays one row at a time, preserving strict JSON decoding.

    Wrapper arrays are spooled to disk until the object is classified, since
    record fields and competing wrapper keys can appear after an array.
    """
    stream = _JSONStream(handle, source)
    if stream.peek() == b"[":
        leading_strings = []
        for index, item in enumerate(stream.array(), 1):
            row = strict_json_loads(item, source=f"{source}:{index}")
            if group_strings and isinstance(row, str):
                leading_strings.append(row)
                continue
            yield from leading_strings
            leading_strings.clear()
            group_strings = False
            yield row
        stream.finish()
        if leading_strings:
            yield leading_strings
        return
    if not wrappers or stream.peek() != b"{":
        yield strict_json_loads(stream.value(()), source=source)
        return

    stream.take(b"{")
    record = {}
    arrays = {}
    with TemporaryFile() as spool:
        if stream.peek() != b"}":
            while True:
                key = strict_json_loads(stream.value((b":",)), source=source)
                if not isinstance(key, str) or key in record:
                    raise ValueError(f"{source}: invalid or duplicate JSON object key {key!r}")
                stream.take(b":")
                if key in wrappers and stream.peek() == b"[":
                    start = spool.tell()
                    for item in stream.array():
                        strict_json_loads(item, source=source)
                        spool.write(item.strip().replace(b"\n", b" ").replace(b"\r", b" ") + b"\n")
                    arrays[key] = (start, spool.tell())
                    record[key] = []
                else:
                    record[key] = strict_json_loads(stream.value((b",", b"}")), source=source)
                if stream.peek() == b"}":
                    break
                stream.take(b",")
        stream.take(b"}")
        stream.finish()
        wrapper = select_wrapper(record)
        if wrapper is not None:
            start, end = arrays[wrapper]
            spool.seek(start)
            while spool.tell() < end:
                yield strict_json_loads(spool.readline(), source=source)
        else:
            for key, (start, end) in arrays.items():
                spool.seek(start)
                while spool.tell() < end:
                    record[key].append(strict_json_loads(spool.readline(), source=source))
            yield record


def decode_csv_fields(row, fields, *, source):
    """Decode JSON cells for columns whose stage schema expects structured values."""
    for key in fields:
        value = row.get(key)
        if value:
            row[key] = strict_json_loads(value, source=f"{source}: {key}")
        elif value == "":
            row.pop(key)
    return row


def iter_structured_rows(path, *, raw=None, wrappers=(), select_wrapper=None):
    """Yield a source location and decoded record for each structured input row."""
    name = str(path).lower()
    if name.endswith((".csv", ".parquet")):
        for index, row in iter_table_rows(path, raw=raw):
            yield f"{path}:{index}", row
    elif name.endswith((".jsonl", ".jsonl.gz")):
        with open_jsonl(path, raw) as lines:
            for index, line in enumerate(lines, 1):
                if index == 1:
                    line = line.removeprefix(b"\xef\xbb\xbf")
                if line.strip():
                    source = f"{path}:{index}"
                    yield source, strict_json_loads(line, source=source)
    elif name.endswith(".json"):
        if raw is None:
            with Path(path).open("rb") as handle:
                yield from iter_structured_rows(
                    path, raw=handle, wrappers=wrappers, select_wrapper=select_wrapper,
                )
        else:
            rows = iter_json_rows(raw, path, wrappers=wrappers, select_wrapper=select_wrapper)
            for index, row in enumerate(rows, 1):
                yield f"{path}:{index}", row
    else:
        raise ValueError(f"{path}: unsupported structured input format")
