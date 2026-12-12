"""Stream JSON objects or array records with ijson."""

from decimal import InvalidOperation
from typing import Any, Iterator, Mapping, TextIO

from . import ReaderItem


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
    if layout not in ('auto', 'object', 'array'):
        raise ValueError('json_layout must be auto, object, or array')
    if records_path and layout == 'object':
        raise ValueError('records_path selects an array and cannot be used with json_layout: object')

    next_position = None
    utf8_stream = _UTF8Stream(stream)
    # The pure Python backend preserves escaped lone surrogates instead of replacing them.
    events = json_parser.basic_parse(utf8_stream)
    try:
        first = next(events, None)
        if first is None:
            yield ReaderItem(None, error=utf8_stream.error or 'Empty JSON document')
            return
        if records_path or layout == 'array' or (layout == 'auto' and first[0] == 'start_array'):
            next_position = 1
            for parts in _array_values(events, first, records_path):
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
            yield ReaderItem(next_position, error=utf8_stream.error)
    except _InvalidLayout as exc:
        yield ReaderItem(None, error=str(exc))
    except UnicodeError:
        yield ReaderItem(next_position, error='Invalid text encoding in JSON document')
    except (JSONError, InvalidOperation, OverflowError, ValueError):
        yield ReaderItem(next_position, error=utf8_stream.error or 'Invalid JSON document')
    finally:
        events.close()


class _InvalidLayout(Exception):
    pass


class _DuplicateKey(Exception):
    pass


class _UniqueFields(dict):
    def __setitem__(self, key, value):
        if key in self:
            raise _DuplicateKey
        super().__setitem__(key, value)


class _UTF8Stream:
    """Adapt the configured input encoding to the parser's UTF-8 interface."""

    def __init__(self, stream: TextIO):
        self.stream = stream
        self.error: str | None = None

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
        try:
            return text.encode('utf-8')
        except UnicodeEncodeError as error:
            # Drive the parser to EOF at the first decoding error while retaining prior events.
            self.error = 'Invalid text encoding in JSON document'
            return text[:error.start].encode('utf-8')


def _build_item(parts, position: int) -> ReaderItem:
    from ijson.common import ObjectBuilder

    builder = ObjectBuilder(map_type=_UniqueFields)
    try:
        for event, value in parts:
            builder.event(event, value)
    except _DuplicateKey:
        for _ in parts:
            pass
        return ReaderItem(position, error='JSON record contains a duplicate object key')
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


def _array_values(events, first, path):
    if not path:
        if first[0] != 'start_array':
            raise _InvalidLayout('JSON record list must be an array')
        for element in events:
            if element[0] == 'end_array':
                return
            yield _value_events(events, element)
        return

    if first[0] != 'start_map':
        raise _InvalidLayout('JSON records_path must traverse object keys')
    found = False
    for event, key in events:
        if event == 'end_map':
            break
        item = next(events)
        if key == path[0]:
            if found:
                raise _InvalidLayout('JSON records_path matched a duplicate object key')
            yield from _array_values(events, item, path[1:])
            found = True
        else:
            for _ in _value_events(events, item):
                pass
    if not found:
        raise _InvalidLayout('JSON records_path is missing')
