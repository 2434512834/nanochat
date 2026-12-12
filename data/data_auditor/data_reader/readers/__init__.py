"""Format-specific source readers."""

import re
from dataclasses import dataclass
from typing import Any

_UNDECODED_BYTES = re.compile(r'[\udc80-\udcff]')


@dataclass(frozen=True)
class ReaderItem:
    position: int | None
    raw: Any = None
    error: str | None = None


def has_undecoded_bytes(text: str) -> bool:
    """Detect the byte placeholders produced by the surrogateescape decoder."""
    return _UNDECODED_BYTES.search(text) is not None
