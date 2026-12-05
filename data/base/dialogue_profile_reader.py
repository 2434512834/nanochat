"""Streaming JSON records for the read-only BASE dialogue profiler."""

import hashlib
import re

from nanochat.fingerprints import strict_json_loads


JSON_MARKS = re.compile(rb'["\\{}\[\],]')
JSON_SPACE = b" \t\r\n"


def array_items(handle, chunk):
    """Split a top-level array at unquoted, unnested commas."""
    item = bytearray()
    in_string = escaped = closed = had_item = False
    depth = 0
    previous = -1
    chunk = chunk or handle.read(65536)
    while chunk:
        start = 0
        if closed:
            if chunk.strip(JSON_SPACE):
                raise ValueError("trailing data after JSON array")
            chunk = handle.read(65536)
            continue
        for match in JSON_MARKS.finditer(chunk):
            offset = match.start()
            mark = match[0]
            if in_string:
                if escaped and offset == previous + 1:
                    escaped = False
                else:
                    escaped = mark == b"\\"
                    if mark == b'"':
                        in_string = False
                previous = offset
            elif mark == b'"':
                previous = offset
                in_string = True
            elif mark in (b"[", b"{"):
                depth += 1
            elif depth and mark in (b"}", b"]"):
                depth -= 1
            elif depth == 0 and mark in (b",", b"]"):
                item.extend(chunk[start:offset])
                if item.strip(JSON_SPACE) or mark == b"," or had_item:
                    yield bytes(item)
                item.clear()
                had_item = True
                start = offset + 1
                if mark == b"]":
                    closed = True
                    if chunk[start:].strip(JSON_SPACE):
                        raise ValueError("trailing data after JSON array")
                    break
        if not closed:
            item.extend(chunk[start:])
        if in_string:
            previous -= len(chunk)
        chunk = handle.read(65536)
    if not closed:
        raise ValueError("unterminated JSON array")


def json_rows(path):
    with path.open("rb") as handle:
        prefix = handle.read(65536).removeprefix(b"\xef\xbb\xbf")
        while prefix and not prefix.strip(JSON_SPACE):
            prefix = handle.read(65536)
        prefix = prefix.lstrip(JSON_SPACE)
        if not prefix.startswith(b"["):
            yield prefix + handle.read()
            return
        # A top-level array consisting exclusively of strings is one LCCC
        # conversation, matching the existing BASE input contract.
        strings = []
        is_collection = False
        for item in array_items(handle, prefix[1:]):
            if not is_collection:
                if item.lstrip(JSON_SPACE).startswith(b'"'):
                    strings.append(item)
                    continue
                is_collection = True
                for previous in strings:
                    yield previous
                strings.clear()
            yield item
        if strings:
            yield b"[" + b",".join(strings) + b"]"


def iter_profile_records(path):
    if path.suffix.lower() != ".json":
        from data.base.prepare_base_dialogue import iter_records

        yield from iter_records(path)
        return

    index = 0
    try:
        for index, item in enumerate(json_rows(path), 1):
            location = {"file": str(path), "record": index}
            digest = "sha256:" + hashlib.sha256(item).hexdigest()
            try:
                raw = strict_json_loads(item, source=location)
            except (ValueError, RecursionError):
                yield location, digest, None, "invalid_json"
            else:
                yield location, digest, raw, None
    except ValueError:
        yield {"file": str(path), "record": index + 1}, None, None, "invalid_json_array"
