"""Content-preserving signals shared by corpus audit and Parquet quality checks."""

import unicodedata


def count_control_characters(text: str) -> int:
    return sum(unicodedata.category(char) == "Cc" and char not in "\n\r\t" for char in text)
