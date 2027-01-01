"""Check the Dense profile against the pinned MiniMind-3 forward equations."""

import pytest
import torch
import torch.nn.functional as F

from nanochat.generation.cache import KVCache
from nanochat.gpt import GPT, GPTConfig


@pytest.mark.parametrize("backend", ["sdpa-flash", "sdpa-fa2"])
def test_pinned_torch_flash_rejects_packed_documents_before_allocation(backend):
    from nanochat.flash_attention import resolve_attention_backend

    with pytest.raises(ValueError, match="cannot apply packed document masks"):
        resolve_attention_backend("cuda", torch.bfloat16, 96, backend, packed=True)


def test_minimind3_profile_uses_the_reference_shape_and_context():
    from scripts.model_scale import preview_model
    from scripts.training_cli import base_parser

    options = base_parser().parse_args([
        "--text-profile=minimind3", "--depth=8", "--aspect-ratio=96", "--head-dim=96",
        "--attention=gqa-4", "--window-pattern=L", "--max-seq-len=340",
        "--ffn-activation=swiglu", "--ffn-hidden-dim=2432", "--tie-word-embeddings",
        "--embedding-precision=C",
    ])
    model = preview_model(options, 6400, "float32")
    assert model.config.text_profile == "minimind3"
    assert model.rotary_capacity == 32768
    assert model.num_scaling_params()["total"] == 63_912_192
    assert model.transformer.h[0].attn.q_norm.eps == 1e-6
    assert model.lm_head.weight is model.transformer.wte.weight


def test_minimind3_forward_loss_and_cached_decode_match_reference():
    model = GPT(GPTConfig(sequence_len=8, vocab_size=128, n_layer=2, n_head=2, n_kv_head=1,
                          n_embd=64, ffn_hidden_dim=96, text_profile="minimind3", compute_dtype="float32",
                          tie_word_embeddings=True, window_pattern="L"))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa-math")
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.q_norm.weight.copy_(torch.linspace(.7, 1.4, 32))
            block.attn.k_norm.weight.copy_(torch.linspace(1.3, .8, 32))
        model.final_norm.weight.mul_(8)

    ids = torch.tensor([[1, 5, 2, 7, 9]])
    targets = ids.roll(-1, dims=1)
    expected = dense_reference(model, ids)
    torch.testing.assert_close(model(ids), expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(model(ids, targets), F.cross_entropy(expected.flatten(0, 1), targets.flatten()))

    optimizer = model.setup_optimizer(matrix_optimizer="muon")
    norm_params = {model.final_norm.weight, model.transformer.h[0].attn.q_norm.weight}
    assert all(group["kind"] == "adamw" for group in optimizer.param_groups
               if norm_params.intersection(group["params"]))
    model(ids, targets).backward()
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in norm_params)

    model.eval()
    cache = KVCache(1, 1, 8, 32, 2, torch.device("cpu"), torch.float32)
    with torch.inference_mode():
        model(ids[:, :4], kv_cache=cache, logits_mode="none")
        actual = model(ids[:, 4:], kv_cache=cache)
    torch.testing.assert_close(actual[:, -1], expected[:, -1], rtol=2e-5, atol=2e-5)


def dense_reference(model, ids):
    def normalize(x, weight):
        return (x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()) * weight

    positions = torch.arange(ids.size(1))
    freqs = positions[:, None] * (1e6 ** (-torch.arange(0, 32, 2) / 32))
    cos, sin = freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]

    def rotate(x):
        left, right = x.chunk(2, dim=-1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)

    states = model.transformer.wte(ids)
    for layer in model.transformer.h:
        attn = layer.attn
        h = normalize(states, layer.attn_norm.weight)
        q = rotate(normalize(F.linear(h, attn.c_q.weight).unflatten(-1, (2, 32)), attn.q_norm.weight))
        k = rotate(normalize(F.linear(h, attn.c_k.weight).unflatten(-1, (1, 32)), attn.k_norm.weight))
        v = F.linear(h, attn.c_v.weight).unsqueeze(2)
        scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-2, -1) / (32 ** .5)
        mask = positions[:, None] >= positions[None, :]
        context = (scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v.transpose(1, 2))
        states = states + F.linear(context.transpose(1, 2).flatten(-2), attn.c_proj.weight)
        h = normalize(states, layer.ffn_norm.weight)
        hidden = F.silu(F.linear(h, layer.mlp.c_gate.weight)) * F.linear(h, layer.mlp.c_fc.weight)
        states = states + F.linear(hidden, layer.mlp.c_proj.weight)
    return F.linear(normalize(states, model.final_norm.weight), model.transformer.wte.weight)
