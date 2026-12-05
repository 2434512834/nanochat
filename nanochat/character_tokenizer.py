"""Standalone Unicode character vocabulary with lossless UTF-8 byte fallback."""

import json
from pathlib import Path

from nanochat.text import TOKENIZER_RESERVED_STRINGS, normalize_tokenizer_text

SCHEMA = "nanochat.character_tokenizer.v1"
DEFAULT_CHARACTERS = "0123456789+-*/=^%.,:;()[]{}<>!|&_\\?×÷±√≈≠≤≥∞∑∫∂∈∉→← °\n\t"


class CharacterTokenizer:
    def __init__(self, characters):
        if not isinstance(characters, list) or any(
            not isinstance(char, str) or len(char) != 1 or normalize_tokenizer_text(char) != char
            for char in characters
        ):
            raise ValueError("characters must be a list of individual NFC Unicode characters")
        if len(set(characters)) != len(characters):
            raise ValueError("duplicate characters in vocabulary")
        self.characters = characters
        self.char_ids = {char: 256 + i for i, char in enumerate(characters)}
        self.special_ids = {
            token: 256 + len(characters) + i
            for i, token in enumerate(TOKENIZER_RESERVED_STRINGS)
        }

    @classmethod
    def from_file(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if set(payload) != {"schema", "characters", "special_tokens"} or payload["schema"] != SCHEMA:
            raise ValueError("unsupported character vocabulary format")
        if payload["special_tokens"] != list(TOKENIZER_RESERVED_STRINGS):
            raise ValueError("special token layout mismatch")
        return cls(payload["characters"])

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA,
            "characters": self.characters,
            "special_tokens": list(TOKENIZER_RESERVED_STRINGS),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def get_vocab_size(self):
        return 256 + len(self.characters) + len(self.special_ids)

    def encode_ordinary(self, text):
        result = []
        for char in normalize_tokenizer_text(text):
            token_id = self.char_ids.get(char)
            result.extend([token_id] if token_id is not None else char.encode("utf-8"))
        return result

    def encode_special(self, token):
        return self.special_ids[token]

    def decode(self, ids):
        parts = []
        for token_id in ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise ValueError("token IDs must be integers")
            if 0 <= token_id < 256:
                parts.append(bytes([token_id]))
            elif 256 <= token_id < 256 + len(self.characters):
                parts.append(self.characters[token_id - 256].encode("utf-8"))
            elif token_id in self.special_ids.values():
                token = next(key for key, value in self.special_ids.items() if value == token_id)
                parts.append(token.encode("utf-8"))
            else:
                raise ValueError(f"unknown token ID: {token_id}")
        return b"".join(parts).decode("utf-8")
