"""Read independently encoded JSON documents by physical line."""

import json
from decimal import Decimal, InvalidOperation
from typing import Iterator, TextIO

from . import ReaderItem, has_undecoded_bytes


def _reject_nonfinite_number(value: str) -> None:
    raise ValueError('JSON numbers must be finite')


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError('JSON object keys must be unique')
    return fields


def read_jsonl(stream: TextIO) -> Iterator[ReaderItem]:
    for line_number, line in enumerate(stream, start=1):
        if has_undecoded_bytes(line):
            yield ReaderItem(line_number, error='Invalid text encoding in JSONL line')
            continue
        try:
            raw = json.loads(line, parse_float=Decimal, parse_constant=_reject_nonfinite_number, object_pairs_hook=_unique_fields)
        except (ValueError, InvalidOperation, RecursionError):
            yield ReaderItem(line_number, error='Invalid JSONL line')
        else:
            yield ReaderItem(line_number, raw)
