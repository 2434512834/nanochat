"""Shared configuration for native tokenizer training entries."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from nanochat.tokenizer import MAX_TOKENIZER_VOCAB_SIZE, SPECIAL_TOKEN_IDS_V1, TOKENIZER_MODES
from nanochat.training_config import DEFAULT_VOCAB_SIZE


def read_tokenizer_config(path):
    try:
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid tokenizer YAML in {path}: {error}") from error
    if not isinstance(document, dict) or "tokenizer" not in document:
        raise ValueError(f"Missing tokenizer mapping in {path}")
    return document["tokenizer"]


@dataclass(frozen=True)
class TokenizerTrainingConfig:
    mode: str = "bpe"
    vocab_size: int = DEFAULT_VOCAB_SIZE
    max_chars: int = 2_000_000_000
    doc_cap: int = 10_000
    seed: int = 42

    def __post_init__(self):
        if self.mode not in TOKENIZER_MODES:
            raise ValueError(f"Invalid tokenizer mode {self.mode!r}; choose bpe, jieba or character")
        minimum = 256 + len(SPECIAL_TOKEN_IDS_V1)
        if type(self.vocab_size) is not int or not minimum <= self.vocab_size <= MAX_TOKENIZER_VOCAB_SIZE:
            raise ValueError(f"Tokenizer vocabulary size must be an integer in [{minimum}, {MAX_TOKENIZER_VOCAB_SIZE}]")
        if any(type(value) is not int or value < 1 for value in (self.max_chars, self.doc_cap)):
            raise ValueError("Tokenizer max_chars and doc_cap must be positive integers")
        if type(self.seed) is not int:
            raise ValueError("Tokenizer seed must be an integer")

    @classmethod
    def from_mapping(cls, values):
        if not isinstance(values, dict):
            raise ValueError("tokenizer must contain a YAML mapping")
        unknown = values.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"Unknown tokenizer settings {sorted(map(str, unknown))}")
        return cls(**values)

    @classmethod
    def from_yaml(cls, path):
        return cls.from_mapping(read_tokenizer_config(path))
