import pytest
import torch

from nanochat.attention_common import CausalSelfAttention
from nanochat.attention.mla import MultiHeadLatentAttention
from nanochat.attention_report import configure_training_attention
from nanochat.flash_attention import SDPA
from nanochat.gpt import GPT
from nanochat.model_config import GPTConfig, validate_model_config


@pytest.mark.parametrize("p", [-0.1, 1.0, float("nan"), True])
def test_invalid_dropout(p):
    with pytest.raises(ValueError, match="attention_dropout"):
        validate_model_config(GPTConfig(attention_dropout=p))


def test_attention_dropout_training_only():
    config = GPTConfig(n_head=2, n_kv_head=1, n_embd=16)
    assert config.attention_dropout == 0.0
    layer = CausalSelfAttention(config, 0)
    x = torch.randn(2, 12, 16)
    args = (x, (torch.ones(4), torch.zeros(4)), (5, 0), None)
    baseline = layer(*args)
    torch.testing.assert_close(layer(*args), baseline)
    layer.attention_dropout = 0.5
    out = layer(*args)
    assert not torch.equal(out, layer(*args))
    out.sum().backward()
    assert torch.isfinite(layer.c_q.weight.grad).all()
    torch.testing.assert_close(layer.eval()(*args), baseline)


@pytest.mark.parametrize("backend", ["fa3", "fa4"])
def test_continuous_dropout_rejects_unsupported_backend_at_admission(backend, monkeypatch, tmp_path):
    model = GPT(GPTConfig(n_layer=2, n_embd=32, n_head=2, n_kv_head=2, sequence_len=8,
                          vocab_size=128, attention_dropout=.05))
    def must_not_load(*args, **kwargs):
        raise AssertionError("attempted to load an incompatible backend")
    monkeypatch.setattr(model, "configure_attention_backend", must_not_load)
    with pytest.raises(RuntimeError, match=r"attention_dropout.*requires SDPA or FA2"):
        configure_training_attention(model, torch.device("cpu"), backend, 1, False, tmp_path, 0)


@pytest.mark.parametrize(("constructor", "kv_heads"), [
    (CausalSelfAttention, 2), (CausalSelfAttention, 1), (MultiHeadLatentAttention, 2),
])
@pytest.mark.parametrize("dropout", [.05, .1])
def test_packed_sdpa_dropout_replays_rng_and_is_disabled_in_eval(constructor, kv_heads, dropout):
    torch.manual_seed(42)
    layer = constructor(GPTConfig(n_embd=16, n_head=2, n_kv_head=kv_heads, attention_dropout=dropout), 0)
    x = torch.randn(2, 12, 16, requires_grad=True)
    positions = torch.arange(12)
    document = positions // 4
    mask = ((document[:, None] == document) & (positions[:, None] >= positions))[None, None]
    cos_sin = (torch.ones(4), torch.zeros(4))
    args = (x, cos_sin, (-1, 0), None, SDPA, mask)
    state = torch.get_rng_state()
    first = layer(*args)
    torch.set_rng_state(state)
    repeated = layer(*args)
    assert torch.equal(first, repeated)
    assert not torch.equal(first, layer(*args))
    first.square().sum().backward()
    assert torch.isfinite(first).all() and torch.isfinite(x.grad).all()
    layer.eval()
    evaluated = layer(*args)
    layer.train()
    layer.attention_dropout = 0.0
    assert not torch.equal(first, evaluated)
    torch.testing.assert_close(evaluated, layer(*args))
