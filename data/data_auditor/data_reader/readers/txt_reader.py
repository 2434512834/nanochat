"""Partition plain text while preserving every decoded character."""

from functools import partial
from typing import Any, Iterator, Mapping, TextIO

from . import ReaderItem, has_undecoded_bytes

_CHUNK_SIZE = 64 * 1024


def read_txt(stream: TextIO, source: Mapping[str, Any]) -> Iterator[ReaderItem]:
    mode = source.get('text_mode', 'line')
    if mode == 'line':
        texts = stream
    elif mode == 'file':
        text = stream.read()
        texts = (text,) if text else ()
    elif mode == 'separator':
        separator = source.get('separator')
        if not isinstance(separator, str) or not separator:
            raise ValueError('separator must be a non-empty string in text_mode: separator')
        texts = _separated_records(stream, separator)
    else:
        raise ValueError('text_mode must be line, file, or separator')

    for position, text in enumerate(texts, start=1):
        if has_undecoded_bytes(text):
            yield ReaderItem(position, error='Invalid text encoding in TXT record')
        else:
            yield ReaderItem(position, text)


def _separated_records(stream: TextIO, separator: str) -> Iterator[str]:
    parts = []
    tail = ''
    for chunk in iter(partial(stream.read, _CHUNK_SIZE), ''):
        block = tail + chunk
        start = 0
        while (boundary := block.find(separator, start)) != -1:
            end = boundary + len(separator)
            parts.append(block[start:end])
            yield ''.join(parts)
            parts.clear()
            start = end
        # Keep enough characters to resolve a possible separator across the read boundary.
        cut = max(start, len(block) - len(separator) + 1)
        if cut > start:
            parts.append(block[start:cut])
        tail = block[cut:]
    if parts or tail:
        parts.append(tail)
        yield ''.join(parts)
