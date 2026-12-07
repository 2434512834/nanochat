import json
import random
import subprocess
import sys

import pytest

from nanochat.tokenizer.tokenizer import (
    TOKEN_BYTES_FILE,
    TOKENIZER_ADDED_TOKENS,
    RustBPETokenizer,
    load_tokenizer_from_dir,
)
from scripts.tokenizer.tok_train import build_token_bytes, write_tokenizer_artifacts


@pytest.fixture(scope="module")
def bpe():
    pytest.importorskip("rustbpe")
    return RustBPETokenizer.train_from_iterator(iter(["中文中文 ababab abcabc 🙂🙂"] * 4), 276)


def test_bpe_random_unicode_roundtrip(bpe):
    rng = random.Random(42)
    inputs = ["", "9" * 10000, "繁體English𠮷🧑🏽‍💻\r\ne\u0301" * 100]
    for _ in range(512):
        points = [rng.randrange(0x110000 - 0x800) for _ in range(rng.randrange(1, 80))]
        inputs.append("".join(chr(point + (0x800 if point >= 0xD800 else 0)) for point in points))
    for text in inputs:
        ids = bpe.encode_ordinary(text)
        assert bpe.decode(ids) == text
        assert b"".join(bpe.decode_single_token_bytes(i) for i in ids) == text.encode()
    assert bpe.encode_ordinary("") == []
    assert bpe.decode([255]) == "\ufffd"


def test_bpe_control_tokens_require_explicit_allowlist_on_payload_path(bpe):
    for marker in TOKENIZER_ADDED_TOKENS:
        ordinary = bpe.encode_ordinary(marker)
        explicit = bpe.encode(marker, allowed_special={marker})
        assert len(explicit) == 1
        assert explicit[0] not in ordinary
        assert bpe.encode(marker, allowed_special=None) == ordinary
        assert bpe.decode(ordinary) == bpe.decode(explicit) == marker


def test_bpe_artifact_loads_in_fresh_process_and_rejects_truncation(bpe, tmp_path):
    artifact = tmp_path / "tokenizer"
    write_tokenizer_artifacts(bpe, build_token_bytes(bpe), artifact, {})
    text = "𠮷野家🙂<|im_start|>"
    child = """
import json
import sys
from nanochat.tokenizer.tokenizer import load_tokenizer_from_dir
tokenizer, _ = load_tokenizer_from_dir(sys.argv[1])
print(json.dumps(tokenizer.encode_ordinary(sys.argv[2])))
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(artifact), text],
        check=True, capture_output=True, text=True, timeout=30,
    )
    assert json.loads(result.stdout) == bpe.encode_ordinary(text)

    sidecar = artifact / TOKEN_BYTES_FILE
    sidecar.write_bytes(sidecar.read_bytes()[:-1])
    with pytest.raises((OSError, ValueError), match=TOKEN_BYTES_FILE):
        load_tokenizer_from_dir(artifact)
