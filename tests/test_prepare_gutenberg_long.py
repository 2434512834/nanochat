import gzip
import io
import json

import pytest

from scripts.prepare_gutenberg_long import find_record


class Response:
    def __init__(self, records):
        self.raw = io.BytesIO(gzip.compress(b"".join(json.dumps(row).encode() + b"\n" for row in records)))


def test_stream_stops_at_requested_document():
    records = [{"id": "1", "text": "first"}, {"id": "100", "text": "long book"},
               {"id": "101", "text": "later"}]
    assert find_record(Response(records), "100") == records[1]


def test_missing_document_is_an_error():
    with pytest.raises(ValueError, match="not found"):
        find_record(Response([{"id": "1", "text": "first"}]), "100")
