import math
from types import SimpleNamespace

import pytest
import torch

from chat.continuous_batching import ContinuousBatchingEngine
from chat.engine import KVCache
from chat.kv_cache import KVPagePool, PagedKVBatchView
from nanochat.model.flash_attention import attention_backend, flash_attn
from nanochat.model.gpt import GPT
from nanochat.model.gpt_components import CausalSelfAttention, apply_rotary_emb
from nanochat.model.gpt_config import GPTConfig
from scripts.diagnostics.attention_weights import attention_probabilities


@pytest.mark.parametrize(
    "pattern,layer_idx,fused,last_visible",
    [
        ("full", 0, False, [0, 1, 2, 3, 4, 5, 6]),
        ("alternating_local_global", 0, True, [4, 5, 6]),
        ("alternating_local_global", 1, True, [0, 1, 2, 3, 4, 5, 6]),
        ("local_global_tokens", 0, False, [0, 1, 4, 5, 6]),
    ],
)
@torch.no_grad()
def test_attention_diagnostic_matches_model_window(pattern, layer_idx, fused, last_visible):
    random = torch.Generator().manual_seed(1703)
    batch, time, heads, kv_heads, dim = 2, 7, 4, 2, 6
    layer = CausalSelfAttention(
        GPTConfig(
            n_embd=heads * dim, n_head=heads, n_kv_head=kv_heads, qkv_fusion=fused,
            qk_norm=True, attention_pattern=pattern,
            local_attention_window=0 if pattern == "full" else 2,
            global_attention_tokens=2 if pattern == "local_global_tokens" else 0,
        ),
        layer_idx,
    )
    x = torch.randn(batch, time, heads * dim, generator=random)
    phase = torch.arange(time)[None, :, None, None] * torch.tensor([1.0, 0.2, 0.04])
    cos_sin = phase.cos(), phase.sin()
    probabilities = attention_probabilities(layer, x, cos_sin)

    visible = torch.zeros(time, dtype=torch.bool)
    visible[last_visible] = True
    assert torch.equal(probabilities[:, :, -1, :] > 0, visible.expand(batch, heads, -1))
    assert not probabilities.triu(diagonal=1).any()
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(batch, heads, time))

    values = layer.c_qkv(x)[..., -layer.kv_dim:] if fused else layer.c_v(x)
    values = values.reshape(batch, time, kv_heads, dim).transpose(1, 2)
    values = values.repeat_interleave(heads // kv_heads, dim=1)
    reconstructed = (probabilities @ values).transpose(1, 2).reshape_as(x)
    with attention_backend("sdpa"):
        actual = layer(x, cos_sin, None)
    torch.testing.assert_close(layer.c_proj(reconstructed), actual, atol=2e-6, rtol=2e-5)


def test_grouped_sdpa_gradcheck_fp64():
    generator = torch.Generator().manual_seed(2033)
    q, k, v = (
        torch.randn(1, 3, heads, 4, dtype=torch.float64, generator=generator).requires_grad_()
        for heads in (2, 1, 1)
    )
    with attention_backend("sdpa"):
        assert torch.autograd.gradcheck(
            lambda query, key, value: flash_attn.flash_attn_func(query, key, value, causal=True),
            (q, k, v), eps=1e-6, atol=1e-5, rtol=1e-3,
        )


@pytest.mark.parametrize("batch,time,heads,kv_heads,dim", [(1, 1, 1, 1, 4), (2, 7, 8, 2, 6)])
def test_sdpa_causal_attention_and_gradients_match_explicit_reference(
    batch, time, heads, kv_heads, dim
):
    random = torch.Generator().manual_seed(1701)
    q = torch.randn(batch, time, heads, dim, generator=random, requires_grad=True)
    k = torch.randn(batch, time, kv_heads, dim, generator=random, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    group = heads // kv_heads
    bias = torch.ones(time, time, dtype=torch.bool).triu(1)
    repeated_k = k.repeat_interleave(group, dim=2)
    repeated_v = v.repeat_interleave(group, dim=2)
    scores = torch.einsum("bthd,bshd->bhts", q, repeated_k) / math.sqrt(dim)
    expected = torch.einsum(
        "bhts,bshd->bthd", scores.masked_fill(bias, -torch.inf).softmax(-1), repeated_v
    )
    with attention_backend("sdpa"):
        actual = flash_attn.flash_attn_func(q, k, v, causal=True)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    probe = torch.randn(actual.shape, generator=random)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual, (q, k, v), probe),
        torch.autograd.grad(expected, (q, k, v), probe),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("kv_heads", [2, 4])
def test_gqa_projection_matches_mha_with_grouped_weights_and_gradients(kv_heads):
    random = torch.Generator().manual_seed(1702)
    heads, dim, width = 4, 6, 24
    gqa = CausalSelfAttention(
        GPTConfig(n_embd=width, n_head=heads, n_kv_head=kv_heads, qkv_fusion=True), 0
    )
    mha = CausalSelfAttention(
        GPTConfig(n_embd=width, n_head=heads, n_kv_head=heads, qkv_fusion=False), 0
    )
    group = heads // kv_heads
    with torch.no_grad():
        q, k, v = gqa.c_qkv.weight.split((width, kv_heads * dim, kv_heads * dim))
        mha.c_q.weight.copy_(q)
        mha.c_k.weight.copy_(
            k.reshape(kv_heads, dim, width).repeat_interleave(group, dim=0).flatten(0, 1)
        )
        mha.c_v.weight.copy_(
            v.reshape(kv_heads, dim, width).repeat_interleave(group, dim=0).flatten(0, 1)
        )
        mha.c_proj.weight.copy_(gqa.c_proj.weight)

    # Selecting strided positions supplies a non-contiguous [B,T,C] input.
    x = torch.randn(2, 10, width, generator=random)[:, ::2, :].requires_grad_()
    phase = torch.arange(x.size(1))[:, None] * torch.tensor([1.0, 0.2, 0.04])
    cos_sin = (phase.cos()[None, :, None, :], phase.sin()[None, :, None, :])
    with attention_backend("sdpa"):
        actual = gqa(x, cos_sin, None)
        expected = mha(x, cos_sin, None)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    probe = torch.randn(actual.shape, generator=random)
    gqa_input, gqa_qkv, gqa_out = torch.autograd.grad(
        actual, (x, gqa.c_qkv.weight, gqa.c_proj.weight), probe
    )
    mha_input, mha_q, mha_k, mha_v, mha_out = torch.autograd.grad(
        expected, (x, mha.c_q.weight, mha.c_k.weight, mha.c_v.weight, mha.c_proj.weight), probe
    )
    mha_k = mha_k.reshape(kv_heads, group, dim, width).sum(dim=1).flatten(0, 1)
    mha_v = mha_v.reshape(kv_heads, group, dim, width).sum(dim=1).flatten(0, 1)
    for result, reference in (
        (gqa_input, mha_input),
        (gqa_qkv, torch.cat((mha_q, mha_k, mha_v))),
        (gqa_out, mha_out),
    ):
        torch.testing.assert_close(result, reference, atol=5e-6, rtol=4e-5)


def test_rope_matches_complex_pair_rotation_and_relative_position():
    model = GPT(
        GPTConfig(
            sequence_len=16,
            vocab_size=32,
            n_layer=1,
            n_head=2,
            n_kv_head=1,
            n_embd=12,
            rope_theta=10000,
            rope_scaling="linear",
            rope_scale=2,
        )
    ).float()
    position = torch.tensor([0, 3, 9, 10, 13])
    omega = (1 / 10000 ** (torch.arange(3, dtype=torch.float32) / 3)) / 2
    phase = position[:, None] * omega
    random = torch.Generator().manual_seed(1703)
    inputs = torch.randn(1, 5, 2, 6, generator=random)
    inputs_complex = torch.complex(inputs[..., :3], inputs[..., 3:])
    expected_complex = (
        inputs_complex * torch.polar(torch.ones_like(phase), -phase)[None, :, None, :]
    )
    expected = torch.cat((expected_complex.real, expected_complex.imag), dim=-1)
    actual = apply_rotary_emb(inputs, model.cos[:, position], model.sin[:, position])
    torch.testing.assert_close(actual, expected)
    # Position 3 -> 9 and position 0 -> 6 must give the same Q/K inner product.
    q_and_k = inputs[:, :2]
    later = apply_rotary_emb(q_and_k, model.cos[:, [3, 9]], model.sin[:, [3, 9]])
    early = apply_rotary_emb(q_and_k, model.cos[:, [0, 6]], model.sin[:, [0, 6]])
    torch.testing.assert_close(
        (later[:, 0] * later[:, 1]).sum(-1), (early[:, 0] * early[:, 1]).sum(-1)
    )


def test_dense_gqa_prefill_chunks_and_decode_match_every_full_forward_position():
    torch.manual_seed(1704)
    config = GPTConfig(sequence_len=19, vocab_size=48, n_layer=2, n_head=4, n_kv_head=2, n_embd=24)
    model = GPT(config).float().eval()
    model.init_weights()
    ids = torch.randint(config.vocab_size, (2, config.sequence_len))
    cache = KVCache(2, 2, config.sequence_len, 6, config.n_layer, ids.device, model.compute_dtype)
    assert tuple(cache.k_cache.shape) == tuple(cache.v_cache.shape) == (2, 2, 19, 2, 6)
    outputs = []
    with torch.inference_mode(), attention_backend("sdpa"):
        expected = model(ids)
        for start, stop in ((0, 7), (7, 11), (11, 12), (12, 19)):
            outputs.append(model(ids[:, start:stop], kv_cache=cache))
            assert cache.get_pos() == stop
            assert cache.cache_seqlens.tolist() == [stop, stop]
        with pytest.raises(ValueError, match="configured context"):
            model(ids[:, :1], kv_cache=cache)
    torch.testing.assert_close(torch.cat(outputs, dim=1), expected, atol=5e-6, rtol=4e-5)


@pytest.mark.parametrize("causal", [False, True])
def test_dense_nonuniform_rows_hide_unwritten_cache_positions(causal):
    random = torch.Generator().manual_seed(1705)
    q = torch.randn(2, 2, 4, 8, generator=random)
    k = torch.randn(2, 2, 2, 8, generator=random)
    v = torch.randn(2, 2, 2, 8, generator=random)
    k_cache = torch.full((2, 6, 2, 8), torch.nan)
    v_cache = torch.full_like(k_cache, torch.nan)
    starts = torch.tensor([1, 3], dtype=torch.int32)
    expected = []
    with attention_backend("sdpa"):
        for row, start in enumerate(starts.tolist()):
            k_cache[row, :start] = torch.randn(start, 2, 8, generator=random)
            v_cache[row, :start] = torch.randn(start, 2, 8, generator=random)
            key = torch.cat((k_cache[row, :start], k[row]))[None]
            value = torch.cat((v_cache[row, :start], v[row]))[None]
            expected.append(flash_attn.flash_attn_func(q[row : row + 1], key, value, causal=causal))
        actual = flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=starts, causal=causal
        )
    torch.testing.assert_close(actual, torch.cat(expected))
    assert k_cache[0, 3:].isnan().all()


def test_paged_ragged_rows_hide_unwritten_cache_positions():
    torch.manual_seed(1706)
    config = GPTConfig(sequence_len=8, vocab_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=32)
    model = GPT(config).float().eval()
    model.init_weights()
    pool = KVPagePool(
        num_layers=2,
        num_pages=4,
        page_size=4,
        num_kv_heads=2,
        head_dim=8,
        dtype=model.compute_dtype,
        clear_on_allocate=False,
    )
    pool.k_blocks.fill_(torch.nan)
    pool.v_blocks.fill_(torch.nan)
    ids = torch.tensor([[1, 2, 3, 4, 5], [6, 0, 0, 0, 0]])
    continuation = torch.tensor([[7, 8], [9, 0]])
    with pool.new_request() as first, pool.new_request() as second:
        cache = PagedKVBatchView([first, second])
        with torch.inference_mode(), attention_backend("sdpa"):
            expected = torch.cat((model(ids[:1])[:, -1:], model(ids[1:, :1])), dim=0)
            cache.prepare_append((5, 1))
            actual = model(ids, kv_cache=cache, logits_to_keep=1)
            torch.testing.assert_close(actual, expected, atol=5e-6, rtol=4e-5)
            assert (first.length, second.length) == (5, 1)

            full_first = torch.cat((ids[:1], continuation[:1]), dim=1)
            full_second = torch.cat((ids[1:, :1], continuation[1:, :1]), dim=1)
            expected = torch.cat((model(full_first)[:, -1:], model(full_second)[:, -1:]), dim=0)
            cache.prepare_append((2, 1))
            actual = model(continuation, kv_cache=cache, logits_to_keep=1)
            torch.testing.assert_close(actual, expected, atol=5e-6, rtol=4e-5)
            assert (first.length, second.length) == (7, 2)
    assert pool.allocated_pages == 0


@pytest.mark.parametrize("appending", [False, True])
@pytest.mark.parametrize("global_tokens", [0, 2])
def test_paged_sliding_window_gathers_only_visible_span(monkeypatch, appending, global_tokens):
    generator = torch.Generator().manual_seed(1761)
    q = torch.randn(2, 3, 4, 4, generator=generator)
    k = torch.randn(2, 3, 2, 4, generator=generator)
    v = torch.randn(2, 3, 2, 4, generator=generator)
    k_cache = torch.randn(12, 2, 2, 4, generator=generator)
    v_cache = torch.randn(12, 2, 2, 4, generator=generator)
    table = torch.arange(12, dtype=torch.int32).view(2, 6).flip(1)
    starts = torch.tensor([8, 4], dtype=torch.int32)
    lengths = (3, 1)
    expected = torch.zeros_like(q)
    with attention_backend("sdpa"):
        for row, (start, width) in enumerate(zip(starts.tolist(), lengths, strict=True)):
            key = k_cache[table[row]].flatten(0, 1)[:start]
            value = v_cache[table[row]].flatten(0, 1)[:start]
            if appending:
                key = torch.cat((key, k[row, :width]))
                value = torch.cat((value, v[row, :width]))
            expected[row, :width] = flash_attn.flash_attn_func(
                q[row : row + 1, :width], key[None], value[None],
                causal=True, window_size=(2, 0), global_tokens=global_tokens,
            )[0]

    widths_seen = []
    original_sdpa = torch.nn.functional.scaled_dot_product_attention

    def record_width(query, key, value, **options):
        widths_seen.append(key.size(-2))
        return original_sdpa(query, key, value, **options)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record_width)
    longest = 11 if appending else 8
    with attention_backend("sdpa"):
        actual = flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k if appending else None, v=v if appending else None,
            cache_seqlens=starts, page_table=table, query_lengths=lengths,
            max_cache_length=longest, causal=True, window_size=(2, 0),
            global_tokens=global_tokens,
        )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert widths_seen == [longest if global_tokens else 5]


def test_heterogeneous_batch_matches_greedy_reference_with_early_eos():
    torch.manual_seed(1707)
    config = GPTConfig(sequence_len=12, vocab_size=32, n_layer=1, n_head=4, n_kv_head=2, n_embd=32)
    model = GPT(config).float().eval()
    model.init_weights()
    short_prompt = [1, 2]
    max_tokens = 3
    with torch.inference_mode(), attention_backend("sdpa"):
        eos = model(torch.tensor([short_prompt]))[0, -1].argmax().item()
        long_candidates = torch.arange(3, config.vocab_size).view(-1, 1).expand(-1, 5)
        first_choices = model(long_candidates)[:, -1].argmax(-1)
        long_prompt = long_candidates[first_choices != eos][0].tolist()
        prompts = [short_prompt, long_prompt]
        expected = []
        for prompt in prompts:
            row = list(prompt)
            for _ in range(max_tokens):
                token = model(torch.tensor([row]))[0, -1].argmax().item()
                row.append(token)
                if token == eos:
                    break
            expected.append(row)
        assert len(expected[0]) - len(short_prompt) == 1
        assert len(expected[1]) - len(long_prompt) > 1

        tokenizer = SimpleNamespace(get_stop_token_ids=lambda: {eos})
        with ContinuousBatchingEngine(
            model,
            tokenizer,
            max_batch_size=2,
            page_size=4,
            num_pages=8,
            prefill_chunk_size=2,
            hybrid_batching=True,
            prefix_cache_entries=0,
        ) as engine:
            rows, masks = engine.generate_batch_rows(
                prompts, max_tokens=max_tokens, temperature=0, include_terminal_tokens=True
            )
        assert rows == expected
        assert masks == [
            [0] * len(prompt) + [1] * (len(row) - len(prompt))
            for prompt, row in zip(prompts, rows, strict=True)
        ]
