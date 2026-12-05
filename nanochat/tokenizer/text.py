"""Tokenizer protocol strings and corpus sampling."""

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
    """Cap tokenizer training text, optionally sampling its start with the caller's seeded RNG."""
    if isinstance(doc_cap, bool) or not isinstance(doc_cap, int) or doc_cap < 1:
        raise ValueError("doc_cap must be a positive integer")
    if not isinstance(text, str):
        raise ValueError(f"Tokenizer text must be str, got {type(text).__name__}")
    start = rng.randrange(len(text) - doc_cap + 1) if rng is not None and len(text) > doc_cap else 0
    return text[start : start + doc_cap]
