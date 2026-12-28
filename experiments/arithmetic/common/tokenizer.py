"""Tokenizer loading and the shared arithmetic prompt tokens."""

from nanochat.tokenizer import RustBPETokenizer


def load_tokenizer(directory, expected_sha256=None):
    return RustBPETokenizer.from_directory(directory, expected_sha256=expected_sha256)


def special_ids(tokenizer):
    return tokenizer.get_bos_token_id(), tokenizer.encode_special("<|assistant_end|>")


def encode_prompt(tokenizer, text, bos):
    return [bos] + tokenizer.encode(text)
