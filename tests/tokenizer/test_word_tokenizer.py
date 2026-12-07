import json

import pytest

from nanochat.fingerprints import tokenizer_artifact_fingerprint, tokenizer_fingerprint
from nanochat.tokenizer.tokenizer import load_tokenizer_bundle, load_tokenizer_from_dir
from nanochat.tokenizer.word_tokenizer import WordTokenizer
from scripts.tokenizer.reuse_tokenizer import reuse_tokenizer
from scripts.tokenizer.tok_train import build_token_bytes, write_tokenizer_artifacts


@pytest.mark.parametrize(
    ("texts", "vocab_size", "memory_limit_bytes", "error"),
    [
        ("中文", 512, None, "iterable of documents"),
        ([b"invalid"], 512, None, "documents must be str"),
        (["中文"], 512.0, None, "vocab_size"),
        (["中文"], 2**32, None, "vocab_size"),
        (["中文"], 512, True, "memory_limit_bytes"),
        (["中文"], 512, 0, "memory_limit_bytes"),
    ],
)
def test_word_training_rejects_invalid_inputs(texts, vocab_size, memory_limit_bytes, error):
    with pytest.raises(ValueError, match=error):
        WordTokenizer.train_from_iterator(texts, vocab_size, memory_limit_bytes=memory_limit_bytes)


@pytest.fixture
def tokenizer():
    return WordTokenizer.train_from_iterator(
        ["你好，世界！ 23+19=42", "I love China", "我喜欢Python Hello123", "e\u0301"], 512
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("你好，世界！", ["你", "好", "，", "世", "界", "！"]),
        ("23+19=42", list("23+19=42")),
        ("I love China", ["I", " love", " China"]),
        ("我喜欢Python", ["我", "喜", "欢", "Python"]),
        ("Hello123", ["Hello", "1", "2", "3"]),
        ("e\u0301", ["e\u0301"]),
    ],
)
def test_word_pieces(tokenizer, text, expected):
    ids = tokenizer.encode_ordinary(text)
    assert [tokenizer.decode_single_token_bytes(token_id) for token_id in ids] == [
        piece.encode("utf-8") for piece in expected
    ]
    assert tokenizer.decode(ids) == text


def test_fallback_preserves_unknown_unicode_and_whitespace(tokenizer):
    text = "𰻞 🧑🏽‍💻 unknownWord  	\r\n　\u00a0"
    before = tokenizer.get_vocab_size()
    assert tokenizer.decode(tokenizer.encode_ordinary(text)) == text
    assert tokenizer.get_vocab_size() == before
    assert tokenizer.decode(tokenizer.encode([text], allowed_special=None)[0]) == text


def test_protocol_tokens_are_atomic_only_when_allowed(tokenizer):
    for token in tokenizer.get_added_tokens():
        control_id = tokenizer.encode_special(token)
        assert tokenizer.encode(token) == [control_id]
        assert control_id not in tokenizer.encode_ordinary(token)
        assert tokenizer.decode(tokenizer.encode_ordinary(token)) == token


def test_word_artifact_roundtrip_and_copy(tokenizer, tmp_path, monkeypatch):
    artifact = tmp_path / "tokenizer_word"
    byte_lengths = build_token_bytes(tokenizer)
    write_tokenizer_artifacts(tokenizer, byte_lengths, artifact, {})
    assert (artifact / "character_vocab.json").is_file()
    assert (artifact / "word_vocab.json").is_file()

    loaded, loaded_bytes = load_tokenizer_from_dir(artifact)
    assert isinstance(loaded, WordTokenizer)
    assert list(loaded_bytes) == list(byte_lengths)
    assert tokenizer_fingerprint(artifact) == loaded.semantic_fingerprint.removeprefix("sha256:")
    assert loaded.encode("你好 Python") == tokenizer.encode("你好 Python")

    copied = tmp_path / "copy"
    assert reuse_tokenizer(artifact, copied) == loaded.semantic_fingerprint
    assert tokenizer_artifact_fingerprint(artifact) == tokenizer_artifact_fingerprint(copied)

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("NANOCHAT_TOKENIZER_TYPE", "word")
    runtime, _, runtime_dir = load_tokenizer_bundle()
    assert runtime.semantic_fingerprint == loaded.semantic_fingerprint
    assert runtime_dir == str(artifact)

    words = json.loads((artifact / "word_vocab.json").read_text(encoding="utf-8"))
    words["Hello"] = 1
    (artifact / "word_vocab.json").write_text(json.dumps(words), encoding="utf-8")
    with pytest.raises(ValueError, match="contiguously"):
        load_tokenizer_from_dir(artifact)


def test_word_training_is_deterministic():
    corpus = ["Hello world 你好", "World hello 99.5%"]
    left = WordTokenizer.train_from_iterator(corpus, 290)
    right = WordTokenizer.train_from_iterator(reversed(corpus), 290)
    assert left.get_vocab_size() <= 290
    assert left.encode(corpus) == right.encode(corpus)
