"""Format-specific source readers."""

import re
from dataclasses import dataclass
from typing import Any

_UNDECODED_BYTES = re.compile(r'[\udc80-\udcff]')

# Leave headroom for serializing each record to compute its raw fingerprint.
MAX_JSON_RECORD_DEPTH = 512
JSON_RECORD_TOO_DEEP = 'JSON record exceeds maximum nesting depth'


@dataclass(frozen=True)
class ReaderItem:
    position: int | None
    raw: Any = None
    error: str | None = None
    error_scope: str = 'record'


def has_undecoded_bytes(text: str) -> bool:
    """Detect the byte placeholders produced by the surrogateescape decoder."""
    return _UNDECODED_BYTES.search(text) is not None
