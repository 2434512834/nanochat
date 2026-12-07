"""Experimental, lossless Han-character and Latin-word tokenizer."""

import json
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import regex

from nanochat.fingerprints import WORD_VOCAB_FILES, snapshot_tokenizer_sidecars
from nanochat.tokenizer.tokenizer import (
    BYTE_VOCAB_SIZE,
    MAX_U32,
    MAX_U64,
    TOKENIZER_ADDED_TOKENS,
    TokenizerRuntime,
    _require_sidecar_identity_unchanged,
)

_PATTERN = r"(?:\p{Script=Latin}[\p{Script=Latin}\p{M}]*)|[\s\S]"
_PIECES = regex.compile(_PATTERN)
_WORD = regex.compile(r"\p{Script=Latin}[\p{Script=Latin}\p{M}]*")
_BASE_BYTES = tuple(bytes([value]) for value in range(BYTE_VOCAB_SIZE))


def _pieces(text):
    """Attach one ASCII space to the following non-whitespace piece when possible."""
    pending_space = False
    for match in _PIECES.finditer(text):
        piece = match.group()
        if pending_space:
            if not piece.isspace():
                yield " " + piece
                pending_space = False
                continue
            yield " "
        pending_space = piece == " "
        if not pending_space:
            yield piece
    if pending_space:
        yield " "


@lru_cache(maxsize=128)
def _special_pattern(allowed):
    return re.compile("(" + "|".join(re.escape(token) for token in sorted(allowed, key=lambda t: (-len(t), t))) + ")")


class _WordEncoding:
    """Encoding interface shared with the existing chat protocol runtime."""

    _pat_str = _PATTERN

    def __init__(self, vocabulary):
        self._ordinary_ids = {piece: index for index, piece in enumerate(vocabulary)}
        self._special_tokens = {
            token: len(vocabulary) + index for index, token in enumerate(TOKENIZER_ADDED_TOKENS)
        }
        self.special_tokens_set = frozenset(self._special_tokens)
        self._decoded = (*vocabulary, *(token.encode("utf-8") for token in TOKENIZER_ADDED_TOKENS))
        self.n_vocab = len(self._decoded)

    def encode_ordinary(self, text):
        ids = []
        for piece in _pieces(text):
            data = piece.encode("utf-8")
            token_id = self._ordinary_ids.get(data)
            if token_id is not None:
                ids.append(token_id)
                continue
            if len(piece) > 1 and piece.startswith(" "):
                ids.append(32)
                data = data[1:]
                token_id = self._ordinary_ids.get(data)
                if token_id is not None:
                    ids.append(token_id)
                    continue
            ids.extend(data)
        return ids

    def encode(self, text, *, allowed_special, disallowed_special):
        if not allowed_special:
            return self.encode_ordinary(text)
        ids = []
        for piece in _special_pattern(frozenset(allowed_special)).split(text):
            if piece in allowed_special:
                ids.append(self._special_tokens[piece])
            else:
                ids.extend(self.encode_ordinary(piece))
        return ids

    def encode_ordinary_batch(self, texts, *, num_threads):
        return [self.encode_ordinary(text) for text in texts]

    def encode_batch(self, texts, *, num_threads, allowed_special, disallowed_special):
        return [
            self.encode(text, allowed_special=allowed_special, disallowed_special=disallowed_special)
            for text in texts
        ]

    def encode_single_token(self, text):
        return self._special_tokens[text]

    def decode_single_token_bytes(self, token_id):
        if not 0 <= token_id < self.n_vocab:
            raise KeyError(token_id)
        return self._decoded[token_id]

    def decode(self, ids):
        return b"".join(self.decode_single_token_bytes(token_id) for token_id in ids).decode(
            "utf-8", errors="replace"
        )


class WordTokenizer(TokenizerRuntime):
    """Frozen vocabulary with UTF-8 byte fallback and no pair merges."""

    tokenizer_type = "word"

    def __init__(self, vocabulary):
        self._init_runtime(_WordEncoding(vocabulary), "word")
        self.pretokenizer_contract = {
            "schema": "nanochat.word_pretokenizer.v1",
            "pattern": _PATTERN,
            "ascii_space": "attach_one_to_following_piece",
            "unknown": "utf8_bytes",
        }

    @classmethod
    def train_from_iterator(cls, texts, vocab_size, *, memory_limit_bytes=None):
        if isinstance(texts, (str, bytes, bytearray)):
            raise ValueError("texts must be an iterable of documents")
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise ValueError("vocab_size must be an integer")
        if vocab_size > MAX_U32:
            raise ValueError(f"vocab_size must be <= {MAX_U32}, got {vocab_size}")
        if memory_limit_bytes is not None and (
            isinstance(memory_limit_bytes, bool)
            or not isinstance(memory_limit_bytes, int)
            or not 1 <= memory_limit_bytes <= MAX_U64
        ):
            raise ValueError(f"memory_limit_bytes must be an integer in [1, {MAX_U64}] or None")
        capacity = vocab_size - BYTE_VOCAB_SIZE - len(TOKENIZER_ADDED_TOKENS)
        if capacity < 0:
            raise ValueError("word vocabulary must fit all byte and protocol tokens")
        counts = Counter()
        estimated_bytes = 0
        for text in texts:
            if not isinstance(text, str):
                raise ValueError(f"Tokenizer training documents must be str, got {type(text).__name__}")
            for piece in _pieces(text):
                bare = piece.removeprefix(" ") or piece
                if bare.isspace():
                    continue
                if bare not in counts:
                    estimated_bytes += 160 + len(bare) * 4
                    if memory_limit_bytes is not None and estimated_bytes > memory_limit_bytes:
                        raise MemoryError("Word tokenizer vocabulary counts exceeded the memory budget")
                counts[bare] += 1

        vocabulary = list(_BASE_BYTES)
        for piece in sorted(counts, key=lambda value: (-counts[value], value)):
            data = piece.encode("utf-8")
            variants = (b" " + data,) if len(data) == 1 else (data, b" " + data)
            if len(variants) <= capacity:
                vocabulary.extend(variants)
                capacity -= len(variants)
            if capacity == 0:
                break
        return cls(vocabulary)

    def core_metadata(self):
        return {
            **super().core_metadata(),
            "schema": "nanochat.word_tokenizer.v1",
            "tokenizer_type": self.tokenizer_type,
            "training_backend": "python_word_frequency",
            "runtime_backend": "python_word",
        }

    def save_sidecars(self, tokenizer_dir):
        root = Path(tokenizer_dir)
        root.mkdir(parents=True, exist_ok=True)
        characters, words = {}, {}
        ordinary_size = self.get_vocab_size() - len(TOKENIZER_ADDED_TOKENS)
        for token_id in range(BYTE_VOCAB_SIZE, ordinary_size):
            piece = self.decode_single_token_bytes(token_id).decode("utf-8")
            target = words if _is_word(piece) else characters
            target[piece] = token_id
        for filename, value in zip(
            (*WORD_VOCAB_FILES, "special_tokens.json"),
            (characters, words, self.enc._special_tokens),
        ):
            (root / filename).write_text(
                json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    @classmethod
    def from_directory(cls, tokenizer_dir):
        root = os.path.realpath(os.fspath(tokenizer_dir))
        sidecars, digest, identity = snapshot_tokenizer_sidecars(root)
        metadata = sidecars["tokenizer_meta.json"]
        entries = {}
        for filename, words in zip(WORD_VOCAB_FILES, (False, True)):
            vocabulary = sidecars[filename]
            if not isinstance(vocabulary, dict):
                raise ValueError(f"{filename} must contain a vocabulary object")
            for piece, token_id in vocabulary.items():
                bare = piece.removeprefix(" ")
                valid_piece = bool(bare) and not bare.isspace() and (
                    _is_word(piece) if words else len(bare) == 1 and not _is_word(piece)
                )
                if not valid_piece or type(token_id) is not int or token_id in entries:
                    raise ValueError(f"Invalid {filename} token: {piece!r} with ID {token_id!r}")
                entries[token_id] = piece.encode("utf-8")

        if sorted(entries) != list(range(BYTE_VOCAB_SIZE, BYTE_VOCAB_SIZE + len(entries))):
            raise ValueError("Word vocabulary IDs must follow the base byte IDs contiguously")
        vocabulary = (*_BASE_BYTES, *(entries[token_id] for token_id in sorted(entries)))
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Word vocabulary contains duplicate token bytes")
        tokenizer = cls(vocabulary)
        if sidecars["special_tokens.json"] != tokenizer.enc._special_tokens:
            raise ValueError("Word tokenizer protocol IDs do not match the vocabulary")
        for key, value in tokenizer.core_metadata().items():
            if metadata.get(key) != value:
                raise ValueError(f"Word tokenizer metadata mismatch: {key}")
        _require_sidecar_identity_unchanged(identity)
        tokenizer._bind_artifact_dir(root, semantic_fingerprint="sha256:" + digest, sidecar_identity=identity)
        return tokenizer


def _is_word(piece):
    return _WORD.fullmatch(piece.removeprefix(" ")) is not None
