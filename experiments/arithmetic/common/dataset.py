"""JSON helpers that preserve each caller's encoding and formatting choices."""

import json


def read_json(path, *, encoding=None):
    return json.loads(path.read_text(encoding=encoding))


def read_jsonl(path, *, encoding=None):
    return [json.loads(line) for line in path.read_text(encoding=encoding).splitlines()]


def write_json(path, value, *, indent=None, ensure_ascii=True, encoding=None, trailing_newline=False):
    text = json.dumps(value, indent=indent, ensure_ascii=ensure_ascii)
    path.write_text(text + ("\n" if trailing_newline else ""), encoding=encoding)


def write_jsonl(path, rows, *, ensure_ascii=True, encoding=None):
    path.write_text("".join(json.dumps(row, ensure_ascii=ensure_ascii) + "\n" for row in rows), encoding=encoding)
