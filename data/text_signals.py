"""Content-preserving signals shared by corpus audit and Parquet quality checks."""

import re
import unicodedata

# Keep tabs and line breaks. Dialogue control markers are reserved even
# inside a longer string; ordinary code using "<", ">" or "|" is valid.
INVALID_DIALOGUE_CHARACTER = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")
CHAT_MARKER = re.compile(r"<\|(?:bos|(?:user|assistant|system|python|output)_(?:start|end))\|>")
_CONTENT = re.compile(r"[^\s\u034f\u180b-\u180f\ufe00-\ufe0f\U000e0100-\U000e01ef]")


def has_visible_text(text: str) -> bool:
    """Ignore standalone formatting controls and variation selectors without changing text."""
    for match in _CONTENT.finditer(text):
        if unicodedata.category(match[0]) not in ("Cf", "Cc"):
            return True
    return False


def count_control_characters(text: str) -> int:
    return sum(unicodedata.category(char) == "Cc" and char not in "\n\r\t" for char in text)
