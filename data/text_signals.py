"""Content-preserving signals shared by corpus audit and Parquet quality checks."""

import re
import unicodedata

# Keep tabs and line breaks. Dialogue control markers are reserved even
# inside a longer string; ordinary code using "<", ">" or "|" is valid.
INVALID_DIALOGUE_CHARACTER = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")
CHAT_MARKER = re.compile(r"<\|(?:bos|(?:user|assistant|system|python|output)_(?:start|end))\|>")
_CONTENT = re.compile(r"[^\s\u200b-\u200d\ufeff]")


def has_visible_text(text: str) -> bool:
    """Treat whitespace, BOM and zero-width separators alone as empty. Never edit the text."""
    return _CONTENT.search(text) is not None


def count_control_characters(text: str) -> int:
    return sum(unicodedata.category(char) == "Cc" and char not in "\n\r\t" for char in text)
