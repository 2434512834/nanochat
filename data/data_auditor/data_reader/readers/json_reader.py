"""Stream JSON objects or array records with ijson."""

import re
from collections.abc import Iterator, Mapping
from decimal import InvalidOperation
from typing import Any, TextIO

from . import JSON_RECORD_TOO_DEEP, MAX_JSON_RECORD_DEPTH, ReaderItem
from .jsonl_reader import read_jsonl

# The ijson Python backend accepts extra whitespace and some non-JSON
# numbers. Guard just these gaps, outside quoted strings. Examples include
# non-ASCII digits, a leading plus, a missing integer or fractional part.
# Skip entire strings, allowing a chunk to end mid-string or mid-escape.
_LEXICAL_CHECK = re.compile(
    r'"[^"\\]*(?:\\.[^"\\]*)*(?P<end>"|\\?\Z)'
    r'|[^\S \t\r\n]|[^\D0-9]|(?<![eE])\+|(?<=-)\.|(?<=\.)[eE]', re.DOTALL,
)


def read_json(stream: TextIO, source: Mapping[str, Any]) -> Iterator[ReaderItem]:
    from ijson.backends import python as json_parser
    from ijson.common import JSONError

    records_path = source.get('records_path', ())
    if isinstance(records_path, str):
        records_path = records_path.split('.') if records_path else ()
    if not isinstance(records_path, (list, tuple)) or any(
        not isinstance(key, str) or not key for key in records_path
    ):
        raise ValueError('records_path must be a dotted path or a list of object keys')
    layout = source.get('json_layout', 'auto')
    if layout not in ('auto', 'object', 'array', 'lines'):
        raise ValueError('json_layout must be auto, object, array, or lines')
    if records_path and layout in ('object', 'lines'):
        raise ValueError(f'records_path selects an array and cannot be used with json_layout: {layout}')
    if layout == 'lines':
        yield from read_jsonl(stream)
        return

    next_position = None
    document_scope = True
    utf8_stream = _UTF8Stream(stream)
    # The pure Python backend preserves escaped lone surrogates instead of replacing them.
    events = json_parser.basic_parse(utf8_stream)
    try:
        first = next(events, None)
        if first is None:
            yield ReaderItem(None, error=utf8_stream.error or 'Empty JSON document', error_scope='document')
            return
        if records_path or layout == 'array' or (layout == 'auto' and first[0] == 'start_array'):
            next_position = 1
            document_scope = False
            for parts in _array_values(events, first, records_path):
                if parts is None:
                    document_scope = True
                    continue
                yield _build_item(parts, next_position)
                next_position += 1
        elif first[0] == 'start_map':
            next_position = 1
            yield _build_item(_value_events(events, first), 1)
            next_position = None
        else:
            raise _InvalidLayout('JSON document root must be an object or an array')
        # Validate closing containers and any trailing input, including content beyond the selected path.
        next(events, None)
        if utf8_stream.error is not None:
            yield ReaderItem(next_position, error=utf8_stream.error,
                             error_scope='document' if document_scope else 'record')
    except _InvalidLayout as exc:
        yield ReaderItem(None, error=str(exc), error_scope='document')
    except UnicodeError:
        yield ReaderItem(next_position, error='Invalid text encoding in JSON document',
                         error_scope='document' if document_scope else 'record')
    except (JSONError, InvalidOperation, OverflowError, ValueError):
        yield ReaderItem(next_position, error=utf8_stream.error or 'Invalid JSON document',
                         error_scope='document' if document_scope else 'record')
    finally:
        events.close()


class _InvalidLayout(Exception):
    pass


class _InvalidRecord(Exception):
    pass


class _UniqueFields(dict):
    def __setitem__(self, key, value):
        if key in self:
            raise _InvalidRecord('JSON record contains a duplicate object key')
        super().__setitem__(key, value)


class _UTF8Stream:
    """Adapt the configured input encoding to the parser's UTF-8 interface."""

    def __init__(self, stream: TextIO):
        self.stream = stream
        self.error: str | None = None
        self.prefix = ''

    def read(self, size: int = -1) -> bytes:
        if self.error is not None:
            return b''
        try:
            text = self.stream.read(size)
        except OSError:
            self.error = 'Could not read JSON document'
            return b''
        except UnicodeError:
            self.error = 'Invalid text encoding in JSON document'
            return b''
        # Carry only lexical context, never change the input given to ijson.
        # Outside a string, e/E, minus and dot can affect the next number check.
        prefix = self.prefix
        self.prefix = text[-1:] if text and text[-1] in 'eE-.' else ''
        for match in _LEXICAL_CHECK.finditer(prefix + text):
            end = match['end']
            if end is None:
                self.error = 'Invalid JSON document'
                text = text[:match.start() - len(prefix)]
                break
            if end != '"':
                self.prefix = '"' + end
                break
        try:
            return text.encode('utf-8')
        except UnicodeEncodeError as error:
            # Drive the parser to EOF at the first decoding error while retaining prior events.
            self.error = 'Invalid text encoding in JSON document'
            return text[:error.start].encode('utf-8')


def _build_item(parts, position: int) -> ReaderItem:
    from ijson.common import ObjectBuilder

    builder = ObjectBuilder(map_type=_UniqueFields)
    depth = 0
    try:
        for event, value in parts:
            if event in ('start_map', 'start_array'):
                depth += 1
                if depth > MAX_JSON_RECORD_DEPTH:
                    raise _InvalidRecord(JSON_RECORD_TOO_DEEP)
            elif event in ('end_map', 'end_array'):
                depth -= 1
            builder.event(event, value)
    except _InvalidRecord as exc:
        # Consume the rest of this record. Syntax errors must still escape.
        for _ in parts:
            pass
        return ReaderItem(position, error=str(exc))
    return ReaderItem(position, builder.value)


def _value_events(events, first):
    """Consume exactly one value, actively tracking its container boundaries."""
    yield first
    if first[0] not in ('start_map', 'start_array'):
        return
    depth = 1
    for event, value in events:
        yield event, value
        if event in ('start_map', 'start_array'):
            depth += 1
        elif event in ('end_map', 'end_array'):
            depth -= 1
            if depth == 0:
                return


def _remember_key(keys, key, path_key=None):
    if key in keys:
        if key == path_key:
            raise _InvalidLayout('JSON records_path matched a duplicate object key')
        raise _InvalidLayout('JSON document contains a duplicate object key outside the selected records')
    keys.add(key)


def _skip_value(events, first):
    # Check unselected metadata without materializing it. Only open objects need key sets.
    objects = []
    for event, value in _value_events(events, first):
        if event == 'start_map':
            objects.append(set())
        elif event == 'map_key':
            _remember_key(objects[-1], value)
        elif event == 'end_map':
            objects.pop()


def _array_values(events, first, path):
    if not path:
        if first[0] != 'start_array':
            raise _InvalidLayout('JSON record list must be an array')
        for element in events:
            if element[0] == 'end_array':
                yield None  # The selected array closed; only envelope validation remains.
                return
            yield _value_events(events, element)
        return

    if first[0] != 'start_map':
        raise _InvalidLayout('JSON records_path must traverse object keys')
    keys = set()
    for event, key in events:
        if event == 'end_map':
            break
        _remember_key(keys, key, path[0])
        item = next(events)
        if key == path[0]:
            yield from _array_values(events, item, path[1:])
        else:
            _skip_value(events, item)
    if path[0] not in keys:
        raise _InvalidLayout('JSON records_path is missing')
