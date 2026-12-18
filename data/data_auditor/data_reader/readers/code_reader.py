"""Read a source file as one sample, preserving indentation and newlines."""

from . import ReaderItem, has_undecoded_bytes


def read_code(stream, _source):
    text = stream.read()
    if has_undecoded_bytes(text):
        yield ReaderItem(1, error="Invalid text encoding in code file")
    else:
        yield ReaderItem(1, text)
