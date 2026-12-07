"""Tokenizer protocol strings and corpus sampling."""

import regex

_GRAPHEME = regex.compile(r"\X")

TOKENIZER_RESERVED_STRINGS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<think>",
    "</think>",
)


def tokenizer_document_window(text, doc_cap, *, rng=None):
    """Return complete graphemes inside a bounded window measured in code points."""
    if isinstance(doc_cap, bool) or not isinstance(doc_cap, int) or doc_cap < 1:
        raise ValueError("doc_cap must be a positive integer")
    if not isinstance(text, str):
        raise ValueError(f"Tokenizer text must be str, got {type(text).__name__}")
    if len(text) <= doc_cap:
        return text
    start = rng.randrange(len(text) - doc_cap + 1) if rng is not None else 0
    stop = start + doc_cap
    if text.isascii():
        if start and text[start - 1 : start + 1] == "\r\n":
            start += 1
        if stop < len(text) and text[stop - 1 : stop + 1] == "\r\n":
            stop -= 1
        return text[start:stop]

    first = last = None
    # Segment the original text because an arbitrary offset can fall inside a cluster.
    for match in _GRAPHEME.finditer(text):
        left, right = match.span()
        if right > stop:
            break
        if left >= start:
            if first is None:
                first = left
            last = right
    return text[first:last] if first is not None else ""
