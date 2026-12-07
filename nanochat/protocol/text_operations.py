"""Deterministic text operations on original Unicode strings."""


def copy_span(text: str, start: int, end: int) -> str:
    """Copy a half-open span indexed by Unicode code point."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if type(start) is not int or type(end) is not int:
        raise TypeError("span indices must be integers")
    if not 0 <= start <= end <= len(text):
        raise ValueError("span must satisfy 0 <= start <= end <= len(text)")
    return text[start:end]


def replace_literal(text: str, old: str, new: str) -> str:
    """Replace all non-overlapping literal matches without normalization."""
    if not all(isinstance(value, str) for value in (text, old, new)):
        raise TypeError("text, old, and new must be strings")
    if not old:
        raise ValueError("old must not be empty")
    return text.replace(old, new)
