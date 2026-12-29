"""Chinese tokenizer boundaries and snapshot compatibility on controlled text."""

import hashlib
import json
import pickle
from dataclasses import asdict
from importlib.metadata import version

import pytest
import torch

from test_checkpoint_manager import small_config
from nanochat import tokenizer as module
from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint
from nanochat.gpt import GPT
from nanochat.tokenizer import (
    JIEBA_PRETOKENIZER, JIEBA_PRETOKENIZER_V2, RustBPETokenizer,
    SPECIAL_TOKEN_IDS_V1, _jieba_v2_pieces, get_tokenizer, get_tokenizer_dir,
)


EXAMPLES = (
    "我爱吃苹果", "中华人民共和国", "人工智能正在改变世界", "我在北京大学学习",
    "机器学习和深度学习", "自然语言处理", "今天的天气很好。",
    "我爱吃苹果，苹果很好吃。", "我正在使用Python编程", "模型的词表大小为32768",
    "你好，世界！🌍",
)


@pytest.fixture(scope="module")
def chinese_tokenizer():
    assert version("jieba") == "0.42.1"
    corpus = (["我爱吃苹果", "苹果很好吃", "我在北京大学学习", "人工智能正在改变世界"] * 100
              + list(EXAMPLES) * 20 + ["Python代码 32768\r\nEmoji🌍 \ufffd"] * 20)
    return RustBPETokenizer.train_from_iterator(iter(corpus), 1024, jieba=True)


def test_controlled_apple_word_and_script_boundaries(chinese_tokenizer):
    tok = chinese_tokenizer
    assert tok.pretokenizer == JIEBA_PRETOKENIZER_V2
    assert list(_jieba_v2_pieces("我爱吃苹果", tok._segmenter)) == ["我", "爱", "吃", "苹果"]
    assert [tok.id_to_token(i) for i in tok.encode("我爱吃苹果")] == ["我", "爱", "吃", "苹果"]
    assert list(_jieba_v2_pieces("中文Python32768，苹果\r\n", tok._segmenter)) == [
        "中文", "Python", "32768", "，", "苹果", "\r\n",
    ]


def test_same_corpus_default_bpe_can_merge_across_chinese_words():
    corpus = ["我爱吃苹果"] * 100
    ordinary = RustBPETokenizer.train_from_iterator(iter(corpus), 600)
    chinese = RustBPETokenizer.train_from_iterator(iter(corpus), 600, jieba=True)
    text = corpus[0]
    assert [ordinary.id_to_token(i) for i in ordinary.encode(text)] == [text]
    assert [chinese.id_to_token(i) for i in chinese.encode(text)] == ["我", "爱", "吃", "苹果"]
    assert ordinary.decode(ordinary.encode(text)) == chinese.decode(chinese.encode(text)) == text


@pytest.mark.parametrize("text", EXAMPLES + ("", "def f(x):\n  return 3", "A  B\r\nC\t", "\ufffd"))
def test_boundaries_batch_snapshot_and_lossless_roundtrip(chinese_tokenizer, text, tmp_path):
    tok = chinese_tokenizer
    ids = tok.encode(text)
    assert tok.encode([text], num_threads=2) == [ids]
    assert tok.decode(ids) == "".join(tok.decode_stream(ids)) == text
    assert b"".join(tok.decode_single_token_bytes(i) for i in ids) == text.encode()
    pieces = list(_jieba_v2_pieces(text, tok._segmenter))
    assert "".join(pieces) == text
    token_ends = {0}
    offset = 0
    for token_id in ids:
        offset += len(tok.decode_single_token_bytes(token_id))
        token_ends.add(offset)
    boundary = 0
    for piece in pieces:
        boundary += len(piece.encode())
        assert boundary in token_ends  # BPE never crosses an established piece boundary.
    tok.save(tmp_path)
    restored = RustBPETokenizer.from_directory(tmp_path)
    assert restored.encode(text) == ids
    assert restored.to_snapshot_bytes() == tok.to_snapshot_bytes()


def test_unseen_character_falls_back_to_bytes(chinese_tokenizer):
    tok = chinese_tokenizer
    unseen = "\ue000"
    assert tok.encode(unseen) == list(unseen.encode("utf-8"))
    assert tok.decode(tok.encode(unseen)) == unseen


def test_old_jieba_snapshot_keeps_old_encoding_path(chinese_tokenizer):
    new = chinese_tokenizer
    snapshot = json.loads(new.to_snapshot_bytes())
    snapshot["pretokenizer"] = JIEBA_PRETOKENIZER
    legacy_bytes = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    legacy = RustBPETokenizer.from_snapshot_bytes(legacy_bytes)
    text = "中文Python编程，苹果"
    expected = [token for piece in legacy._segmenter.cut(text, HMM=False)
                for token in legacy.enc.encode_ordinary(piece)]
    assert legacy.encode(text) == expected
    assert legacy.to_snapshot_bytes() == legacy_bytes
    assert hashlib.sha256(legacy_bytes).digest() != hashlib.sha256(new.to_snapshot_bytes()).digest()
    assert all(new.encode_special(name) == legacy.encode_special(name) == token_id
               for name, token_id in SPECIAL_TOKEN_IDS_V1.items())


def test_byte_visualization_distinguishes_real_replacement(chinese_tokenizer):
    tok = chinese_tokenizer
    incomplete = tok.enc._mergeable_ranks[b"\xe4"]
    assert tok.id_to_token(incomplete) == "\\xe4"
    assert "\\xe4" in tok.visualize_tokenization([incomplete], [1])
    replacement = tok.enc._mergeable_ranks.get("\ufffd".encode())
    assert replacement is not None
    assert tok.id_to_token(replacement) == "\ufffd"
    assert "\ufffd" in tok.visualize_tokenization([replacement], [0])


def test_explicit_tokenizer_directory_and_sha_binding(chinese_tokenizer, tmp_path, monkeypatch):
    directory = tmp_path / "new-vocab"
    chinese_tokenizer.save(directory)
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "old-base"))
    monkeypatch.setenv("NANOCHAT_TOKENIZER_DIR", str(directory))
    assert get_tokenizer_dir() == directory.resolve()
    assert get_tokenizer().encode(EXAMPLES[0]) == chinese_tokenizer.encode(EXAMPLES[0])
    monkeypatch.setenv("NANOCHAT_TOKENIZER_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        get_tokenizer()


def test_new_chinese_snapshot_stays_bound_to_checkpoint(chinese_tokenizer, tmp_path):
    config = small_config(chinese_tokenizer)
    model = GPT(config)
    model.init_weights()
    save_checkpoint(tmp_path, 1, model.state_dict(), None,
                    {"model_config": asdict(config)}, tokenizer=chinese_tokenizer)
    _, _, metadata, loaded = load_checkpoint_with_tokenizer(tmp_path, 1, torch.device("cpu"))
    assert metadata["tokenizer"]["sha256"] == hashlib.sha256(chinese_tokenizer.to_snapshot_bytes()).hexdigest()
    assert loaded.to_snapshot_bytes() == chinese_tokenizer.to_snapshot_bytes()
    assert loaded.encode(EXAMPLES[0]) == chinese_tokenizer.encode(EXAMPLES[0])


def test_chinese_tokenizer_pickles_for_dataloader_workers(chinese_tokenizer):
    restored = pickle.loads(pickle.dumps(chinese_tokenizer))
    assert restored.to_snapshot_bytes() == chinese_tokenizer.to_snapshot_bytes()
    assert restored.encode(list(EXAMPLES)) == chinese_tokenizer.encode(list(EXAMPLES))


def test_missing_jieba_is_an_actionable_error(monkeypatch):
    module._jieba_tokenizer.cache_clear()
    original = module.version

    def missing(name):
        if name == "jieba":
            from importlib.metadata import PackageNotFoundError
            raise PackageNotFoundError(name)
        return original(name)

    monkeypatch.setattr(module, "version", missing)
    try:
        with pytest.raises(ValueError, match="Install the project dependencies"):
            RustBPETokenizer.train_from_iterator(iter(["中文"]), 300, jieba=True)
    finally:
        module._jieba_tokenizer.cache_clear()


def test_changed_regex_runtime_rejects_new_snapshot_but_not_legacy(chinese_tokenizer, monkeypatch):
    original = module.version
    monkeypatch.setattr(module, "version", lambda name: "0.0" if name == "regex" else original(name))
    with pytest.raises(ValueError, match="regex==2025.9.1"):
        RustBPETokenizer.from_snapshot_bytes(chinese_tokenizer.to_snapshot_bytes())
    old = json.loads(chinese_tokenizer.to_snapshot_bytes())
    old["pretokenizer"] = JIEBA_PRETOKENIZER
    payload = json.dumps(old, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert RustBPETokenizer.from_snapshot_bytes(payload).pretokenizer == JIEBA_PRETOKENIZER
