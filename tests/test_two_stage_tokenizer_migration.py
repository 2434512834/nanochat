import json

import pytest
import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from nanochat.tokenizer import ISN_TOKENS, RustBPETokenizer
from scripts.migrate_instruction_vocab import migrate
from tests.tokenizer_test_helpers import make_tokenizer


def test_append_only_registry():
    old = make_tokenizer()
    new = old.with_instruction_tokens()
    for tok in (old, new):
        loaded = RustBPETokenizer.from_snapshot_bytes(tok.to_snapshot_bytes())
        assert loaded.to_snapshot_bytes() == tok.to_snapshot_bytes()
        assert loaded.encode("aabb复制🙂") == old.encode("aabb复制🙂")
    for i, name in enumerate(ISN_TOKENS, old.get_vocab_size()):
        assert new.encode_special(name) == i and new.decode([i]) == name
        assert i not in new.encode(name)
    bad = json.loads(new.to_snapshot_bytes())
    bad["special_token_registry_version"] = 1
    with pytest.raises(ValueError, match="registry"):
        RustBPETokenizer.from_snapshot_bytes(json.dumps(bad).encode())


def test_model_only_branch(tmp_path):
    tok = make_tokenizer()
    cfg = GPTConfig(sequence_len=64, vocab_size=tok.get_vocab_size(), n_layer=2,
                    n_head=2, n_kv_head=1, n_embd=64, mtp_attention=True)
    model = GPT(cfg)
    model.init_weights()
    state = model.state_dict()
    src, dst = tmp_path / "old", tmp_path / "new"
    save_checkpoint(src, 12, state, None, dict(bind_model_config(cfg), step=12), tokenizer=tok)
    migrate(src, 12, dst)
    expanded, optim, meta, new = load_checkpoint_with_tokenizer(dst, 0, torch.device("cpu"))
    assert optim is None and meta["optimizer_ranks"] == []
    assert new.get_vocab_size() == tok.get_vocab_size() + 2
    for name, old in state.items():
        actual = expanded[name]
        if name in {"lm_head.weight", "transformer.wte.weight"}:
            n = tok.get_vocab_size()
            assert not torch.equal(old[n:n+2], actual[n:n+2])
            actual, old = actual[:n], old[:n]
        torch.testing.assert_close(actual, old, rtol=0, atol=0)
    with pytest.raises(ValueError, match="new checkpoint"):
        migrate(src, 12, dst)
