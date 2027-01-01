"""Chinese tokenizer boundaries and snapshot compatibility on controlled text."""

import hashlib
import pickle
from dataclasses import asdict

import pytest
import torch

from test_checkpoint_manager import small_config
from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint
from nanochat.gpt import GPT
from nanochat.tokenizer import RustBPETokenizer, get_tokenizer, get_tokenizer_dir


EXAMPLES = (
    "我爱吃苹果", "中华人民共和国", "人工智能正在改变世界", "我在北京大学学习",
    "机器学习和深度学习", "自然语言处理", "今天的天气很好。",
    "我爱吃苹果，苹果很好吃。", "我正在使用Python编程", "模型的词表大小为32768",
    "你好，世界！🌍",
)


@pytest.fixture(scope="module")
def chinese_tokenizer():
    corpus = (["我爱吃苹果", "苹果很好吃", "我在北京大学学习", "人工智能正在改变世界"] * 100
              + list(EXAMPLES) * 20 + ["Python代码 32768\r\nEmoji🌍 \ufffd"] * 20)
    return RustBPETokenizer.train_from_iterator(iter(corpus), 1024, mode="character")


@pytest.mark.parametrize("text", EXAMPLES + ("", "def f(x):\n  return 3", "A  B\r\nC\t", "\ufffd"))
def test_boundaries_batch_snapshot_and_lossless_roundtrip(chinese_tokenizer, text, tmp_path):
    tok = chinese_tokenizer
    ids = tok.encode(text)
    assert tok.encode([text], num_threads=2) == [ids]
    assert tok.decode(ids) == "".join(tok.decode_stream(ids)) == text
    assert b"".join(tok.decode_single_token_bytes(i) for i in ids) == text.encode()
    tok.save(tmp_path)
    restored = RustBPETokenizer.from_directory(tmp_path)
    assert restored.encode(text) == ids
    assert restored.to_snapshot_bytes() == tok.to_snapshot_bytes()


def test_unseen_character_falls_back_to_bytes(chinese_tokenizer):
    tok = chinese_tokenizer
    unseen = "\ue000"
    assert tok.encode(unseen) == list(unseen.encode("utf-8"))
    assert tok.decode(tok.encode(unseen)) == unseen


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
