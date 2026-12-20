import pytest
import torch

from nanochat.attention_common import CausalSelfAttention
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
