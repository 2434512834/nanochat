"""Test doubles for training boundaries. Each run owns its own poll sequence."""

import pytest
import tiktoken
import torch

from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKEN_IDS, SPLIT_PATTERN, _FIXED_ENCODING_NAME


def stop_sequence(*requested: bool):
    """Replace StopSignals with an exact sequence. Unexpected extra polls fail the test."""
    polls = iter(requested)

    class ScriptedStop:
        @property
        def requested(self):
            return next(polls)

        def install(self):
            pass

        def restore(self):
            pass

    return ScriptedStop


@pytest.fixture(autouse=True)
def strict_fp32():
    """Isolate FP32 references from TF32 settings inherited through checkpoint loads."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def make_tokenizer(change=None, *, merges=True):
    ranks = {bytes([byte]): byte for byte in range(256)}
    if merges:
        first = len(ranks) + len(SPECIAL_TOKEN_IDS)
        ranks.update({b"aa": first, b"bb": first + 1})
    pattern = SPLIT_PATTERN
    if change == "rank":
        ranks[b"aa"], ranks[b"bb"] = ranks[b"bb"], ranks[b"aa"]
    if change == "regex":
        pattern = r"(?s).+"
    return RustBPETokenizer(tiktoken.Encoding(
        _FIXED_ENCODING_NAME, pat_str=pattern, mergeable_ranks=ranks,
        special_tokens=SPECIAL_TOKEN_IDS,
    ), "<|bos|>")


class SyntheticTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, documents, *, prepend, num_threads):
        return [[prepend] + [token] * (1 + token % 8) for token in map(int, documents)]
