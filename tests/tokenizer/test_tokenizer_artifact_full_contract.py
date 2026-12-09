import json

import pytest

from nanochat.fingerprints import tokenizer_fingerprint
from nanochat.tokenizer.tokenizer import (
    TOKENIZER_ADDED_TOKENS,
    RustBPETokenizer,
    get_token_bytes_for_tokenizer,
    load_tokenizer_from_dir,
)
from scripts.tokenizer.tok_train import build_token_bytes, write_tokenizer_artifacts


def test_bpe_artifact_full_contract(tmp_path):
    pytest.importorskip("rustbpe")
    corpus = ["aaaabbbccabcabab 中文中文𠮷野家 HelloWorld 2**10 🙂👨‍👩‍👧‍👦"] * 10
    tokenizer = RustBPETokenizer.train_from_iterator(iter(corpus), 300, buffer_size=2)
    output = tmp_path / "bpe"
    token_bytes = build_token_bytes(tokenizer)
    write_tokenizer_artifacts(tokenizer, token_bytes, output, {})

    ranks = json.loads((output / "mergeable_ranks.json").read_text())
    assert [row["rank"] for row in ranks] == list(range(300 - len(TOKENIZER_ADDED_TOKENS)))
    assert [bytes.fromhex(row["token_hex"]) for row in ranks[:256]] == [bytes([i]) for i in range(256)]
    added = json.loads((output / "special_tokens.json").read_text())
    assert added == dict(zip(TOKENIZER_ADDED_TOKENS, range(len(ranks), 300), strict=True))
    assert (output / "token_bytes.i32le").stat().st_size == 300 * 4
    assert (output / "tokenizer_meta.json").is_file()

    for _ in range(2):
        loaded, loaded_bytes = load_tokenizer_from_dir(output)
        assert loaded.semantic_fingerprint == f"sha256:{tokenizer_fingerprint(output)}"
        assert list(loaded_bytes) == list(token_bytes)
        for text in [*corpus, "Hello 𠮷野家 e\u0301 🙂\r\n", "Math 358+467; print(x)", *TOKENIZER_ADDED_TOKENS]:
            ids = loaded.encode_ordinary(text)
            assert ids == tokenizer.encode_ordinary(text)
            assert all(token_id < len(ranks) for token_id in ids)
            assert b"".join(loaded.decode_single_token_bytes(i) for i in ids) == text.encode()

    replacement = RustBPETokenizer.train_from_iterator(iter(corpus), 299, buffer_size=2)
    replacement_bytes = build_token_bytes(replacement)
    write_tokenizer_artifacts(replacement, replacement_bytes, output, {})
    active, active_bytes = load_tokenizer_from_dir(output)
    assert active.get_vocab_size() == 299
    assert active.semantic_fingerprint == f"sha256:{tokenizer_fingerprint(output)}"
    assert active.semantic_fingerprint != loaded.semantic_fingerprint
    assert list(active_bytes) == replacement_bytes
    assert get_token_bytes_for_tokenizer(loaded) == loaded_bytes
