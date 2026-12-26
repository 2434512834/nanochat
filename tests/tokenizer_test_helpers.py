"""Small deterministic tokenizer for tests."""

import tiktoken

from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKEN_IDS_V1, SPLIT_PATTERN, _FIXED_ENCODING_NAME


def make_tokenizer(change=None, *, merges=True):
    ranks = {bytes([byte]): byte for byte in range(256)}
    if merges:
        first = len(ranks) + len(SPECIAL_TOKEN_IDS_V1)
        ranks.update({b"aa": first, b"bb": first + 1})
    pattern = SPLIT_PATTERN
    if change == "rank":
        ranks[b"aa"], ranks[b"bb"] = ranks[b"bb"], ranks[b"aa"]
    if change == "regex":
        pattern = r"(?s).+"
    return RustBPETokenizer(tiktoken.Encoding(
        _FIXED_ENCODING_NAME, pat_str=pattern, mergeable_ranks=ranks,
        special_tokens=SPECIAL_TOKEN_IDS_V1,
    ), "<|bos|>")
