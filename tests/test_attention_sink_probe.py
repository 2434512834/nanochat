import copy
from types import SimpleNamespace

import pytest
import torch

from nanochat.attention.dense import CausalSelfAttention
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from scripts.attention_sink_probe import SinkAttention, install_sinks, sink_sdpa


def _gpt(dtype):
    torch.manual_seed(80)
    config = GPTConfig(sequence_len=24, vocab_size=64, n_layer=2, n_embd=32, n_head=8, n_kv_head=1,
                       window_pattern="SL", short_window=3, compute_dtype=dtype)
    model = GPT(config)
    model.init_weights()
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.08)
    return model


def test_sink_softmax_and_gradients_match_explicit_double_oracle():
    rng = torch.Generator().manual_seed(5)
    q = torch.randn(2, 3, 4, 8, generator=rng, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 7, 2, 8, generator=rng, dtype=torch.float64, requires_grad=True)
    v = torch.randn(2, 7, 2, 8, generator=rng, dtype=torch.float64, requires_grad=True)
    sinks = torch.tensor([[-12.0], [0.0], [1.0], [12.0]], dtype=torch.float64, requires_grad=True)
    rows, cols = torch.arange(4, 7)[:, None], torch.arange(7)[None]
    support = ((cols <= rows) & (cols > rows - 3))[None].repeat(2, 1, 1)
    support[1, 0] = False

    q_heads = q.transpose(1, 2)
    k_heads = k.repeat_interleave(2, dim=2).transpose(1, 2)
    v_heads = v.repeat_interleave(2, dim=2).transpose(1, 2)
    rows = ((q_heads @ k_heads.transpose(-2, -1)) / 8**0.5).masked_fill(~support[:, None], -torch.inf)
    logits = torch.cat((rows, sinks.view(1, 4, 1, 1).expand(2, -1, 3, -1)), dim=-1)
    expected = (logits.softmax(dim=-1)[..., :-1] @ v_heads).transpose(1, 2)
    actual = sink_sdpa(q, k, v, support, sinks)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    assert torch.count_nonzero(actual[1, 0]) == 0
    params = (q, k, v, sinks)
    actual_grads = torch.autograd.grad(actual.square().sum(), params)
    expected_grads = torch.autograd.grad(expected.square().sum(), params)
    for grad, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, reference, atol=1e-12, rtol=1e-12)
    assert torch.count_nonzero(actual_grads[-1]) == sinks.numel()


def test_install_preserves_projection_weights_rng_and_strict_state_dict(monkeypatch):
    monkeypatch.setattr(SinkAttention, "query_block", 4)
    model = _gpt("float32")
    unchanged = dict(model.named_parameters())
    rng = torch.get_rng_state()
    assert install_sinks(model) is model
    assert torch.equal(torch.get_rng_state(), rng)
    assert model.attention_backend == "sdpa"
    assert all(unchanged[key] is value for key, value in model.named_parameters() if key in unchanged)
    sinks = [block.attn.sinks for block in model.transformer.h]
    assert all(sink.shape == (8, 1) and sink.dtype == torch.float32 for sink in sinks)
    assert sinks[0] is not sinks[1]

    optimizer = model.setup_optimizer(matrix_optimizer="muon")
    ids = torch.arange(11).unsqueeze(0)
    loss = model(ids, targets=ids + 1)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(sink.grad.isfinite().all() and sink.grad.abs().sum() > 0 for sink in sinks)
    optimizer.step()
    assert all(torch.isfinite(sink).all() and torch.count_nonzero(sink) > 0 for sink in sinks)
    sink_group, = [group for group in optimizer.param_groups if any(p is sinks[0] for p in group["params"])]
    assert sink_group["kind"] == "muon" and {id(p) for p in sink_group["params"]} == {id(s) for s in sinks}
    # Muon's moments are stored together on the group's first matrix.
    momentum = optimizer.state[sink_group["params"][0]]["momentum_buffer"]
    assert momentum.shape == (2, 8, 1) and torch.isfinite(momentum).all()
    assert momentum.abs().sum() > 0

    state = copy.deepcopy(model.state_dict())
    restored = _gpt("float32").eval()
    assert isinstance(restored.transformer.h[0].attn, CausalSelfAttention)
    install_sinks(restored).load_state_dict(state, strict=True)
    torch.testing.assert_close(restored(ids), model.eval()(ids))
    assert restored.config == model.config


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("packed_tuple", [False, True])
@torch.inference_mode()
def test_sinks_preserve_context_chunking_and_packed_boundaries(dtype, packed_tuple, monkeypatch):
    monkeypatch.setattr("nanochat.flash_attention.DOCUMENT_QUERY_BLOCK", 4 if packed_tuple else 128)
    model = install_sinks(_gpt(dtype).eval())
    ids = torch.arange(19).unsqueeze(0)
    full = model(ids)
    config = model.config
    cache = KVCache(1, config.n_kv_head, config.sequence_len, config.attention_head_dim, config.n_layer,
                    model.get_device(), model.compute_dtype, **model.kv_cache_options())
    cache.k_cache.fill_(float("nan"))
    cache.v_cache.fill_(float("inf"))
    partial = [model(chunk, kv_cache=cache) for chunk in ids.split((1, 4, 7, 7), dim=1)]
    torch.testing.assert_close(torch.cat(partial, dim=1), full, atol=1e-6, rtol=1e-4)
    assert cache.get_pos() == ids.size(1) and cache.n_heads == config.n_kv_head

    docs = (torch.arange(19) >= 5).long()[None]
    packed = model(ids, document_ids=docs)
    # Run the second document alone at the same absolute RoPE positions.
    with monkeypatch.context() as positions:
        positions.setattr(model, "cos", model.cos[:, 5:])
        positions.setattr(model, "sin", model.sin[:, 5:])
        separate = model(ids[:, 5:])
    torch.testing.assert_close(packed[:, 5:], separate, atol=1e-6, rtol=1e-4)
    changed = (ids + 21).where(torch.arange(19)[None] < 5, ids)
    torch.testing.assert_close(packed[:, 5:], model(changed, document_ids=docs)[:, 5:], atol=0, rtol=0)


def test_sinks_reject_non_sdpa_execution():
    model = install_sinks(_gpt("float32"))
    layer = model.transformer.h[0].attn
    x = torch.zeros(1, 1, model.config.n_embd)
    with pytest.raises(ValueError, match="require explicit SDPA"):
        layer(x, (model.cos[:, :1], model.sin[:, :1]), (3, 0), None, SimpleNamespace(name="fa2"))


@torch.inference_mode()
def test_gpt_oss_128_token_window_includes_current_token():
    config = GPTConfig(sequence_len=130, vocab_size=64, n_layer=2, n_embd=32, n_head=4, n_kv_head=2,
                       window_pattern="SL", short_window=127, compute_dtype="float32")
    model = GPT(config).eval()
    model.init_weights()
    layer = install_sinks(model).transformer.h[0].attn
    torch.nn.init.normal_(layer.c_proj.weight, std=0.08)
    x = torch.randn(1, 130, config.n_embd)
    rotary = model.cos[:, :130], model.sin[:, :130]

    def last(states):
        return layer(states, rotary, model.window_sizes[0], None)[:, -1]

    expected = last(x)
    outside = x.clone()
    outside[:, :2].add_(4.0)
    torch.testing.assert_close(last(outside), expected, atol=0, rtol=0)
    oldest_visible = x.clone()
    oldest_visible[:, 2].add_(4.0)
    assert not torch.allclose(last(oldest_visible), expected)
