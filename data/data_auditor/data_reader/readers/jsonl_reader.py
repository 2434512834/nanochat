"""Read independently encoded JSON documents by physical line."""

import codecs
import json
import re
from decimal import Decimal, InvalidOperation
from typing import Iterator, TextIO

from . import (
    JSON_RECORD_TOO_DEEP,
    MAX_JSON_RECORD_DEPTH,
    ReaderItem,
    has_undecoded_bytes,
)

_SURROGATES = re.compile(r'[\ud800-\udfff]')


def jsonl_decode_errors(encoding: str) -> str:
    return 'surrogatepass' if codecs.lookup(encoding).name.startswith(('utf-16', 'utf-32')) else 'surrogateescape'


def _reject_nonfinite_number(value: str) -> None:
    raise ValueError('JSON numbers must be finite')


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError('JSON object keys must be unique')
    return fields


def _too_deep(value, depth=0):
    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, list):
        children = value
    else:
        return False
    if depth >= MAX_JSON_RECORD_DEPTH:
        return True
    for child in children:
        if _too_deep(child, depth + 1):
            return True
    return False


def read_jsonl(stream: TextIO) -> Iterator[ReaderItem]:
    for line_number, line in enumerate(stream, start=1):
        if has_undecoded_bytes(line) or _SURROGATES.search(line):
            yield ReaderItem(line_number, error='Invalid text encoding in JSONL line')
            continue
        try:
            raw = json.loads(line, parse_float=Decimal, parse_constant=_reject_nonfinite_number, object_pairs_hook=_unique_fields)
            # Avoid walking ordinary records. Brackets in text and sibling
            # containers only trigger a check, never a rejection by themselves.
            if (len(line) > 2 * MAX_JSON_RECORD_DEPTH
                    and line.count('[') + line.count('{') > MAX_JSON_RECORD_DEPTH
                    and _too_deep(raw)):
                yield ReaderItem(line_number, error=JSON_RECORD_TOO_DEEP)
                continue
        except RecursionError:
            yield ReaderItem(line_number, error=JSON_RECORD_TOO_DEEP)
        except (ValueError, InvalidOperation):
            yield ReaderItem(line_number, error='Invalid JSONL line')
        else:
            yield ReaderItem(line_number, raw)
