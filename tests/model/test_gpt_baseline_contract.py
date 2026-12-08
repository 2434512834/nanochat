import pytest
import torch

from nanochat.runtime.checkpoint_metadata import normalize_gpt_config_dict
from chat.engine import KVCache
from nanochat.model.flash_attention import flash_attn
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig
from chat.kv_cache import KVPagePool, PagedKVBatchView


def _tiny_config(**overrides):
    values = dict(
        sequence_len=8,
        vocab_size=32,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=16,
        attention_pattern="full",
        local_attention_window=0,
        global_attention_tokens=0,
    )
    values.update(overrides)
    return GPTConfig(**values)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="requires real CUDA"
        )),
    ],
)
@torch.no_grad()
def test_explicit_positions_do_not_bypass_token_context_limit(device):
    model = GPT(_tiny_config(sequence_len=2)).to(device)
    model.init_weights()
    tokens = torch.ones((1, 3), dtype=torch.long, device=device)
    positions = torch.tensor([[0, 1, 1]], device=device)
    with pytest.raises(ValueError, match="3 tokens but configured context is 2"):
        model(tokens, position_ids=positions)
    assert model(tokens[:, :2], position_ids=positions[:, :2]).shape == (1, 2, 32)


def test_gqa_requires_kv_heads_to_divide_query_heads():
    with pytest.raises(ValueError, match="n_kv_head must divide n_head"):
        _tiny_config(n_head=6, n_kv_head=4, n_embd=24).validate()


def test_gqa_sdpa_matches_explicitly_repeated_kv_heads():
    random = torch.Generator().manual_seed(7)
    q = torch.randn(1, 5, 4, 8, generator=random)
    k = torch.randn(1, 5, 2, 8, generator=random)
    v = torch.randn(1, 5, 2, 8, generator=random)
    actual = flash_attn.flash_attn_func(q, k, v, causal=True)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.repeat_interleave(2, dim=2).transpose(1, 2),
        v.repeat_interleave(2, dim=2).transpose(1, 2),
        is_causal=True,
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected)
    gqa = GPT(_tiny_config(n_kv_head=1))
    mha = GPT(_tiny_config(n_kv_head=2))
    assert 2 * gqa.kv_bytes_per_token() == mha.kv_bytes_per_token()


def test_gpt_dtype_conversion_keeps_rope_and_tied_weights_consistent():
    model = GPT(_tiny_config(tie_embedding=True))
    model.init_weights()
    model.to(dtype=torch.float64)
    logits = model(torch.tensor([[1, 2, 3]]))
    assert logits.dtype == model.compute_dtype == model.cos.dtype == model.sin.dtype == torch.float64
    assert model.lm_head.weight is model.transformer.wte.weight


def test_ragged_kv_cache_returns_last_valid_logits_and_rolls_back_invalid_request():
    config = _tiny_config(n_kv_head=1)
    model = GPT(config).eval()
    model.init_weights()
    tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]])
    pool = KVPagePool(
        num_layers=config.n_layer, num_pages=4, page_size=4,
        num_kv_heads=config.n_kv_head, head_dim=config.n_embd // config.n_head,
        dtype=model.compute_dtype,
    )
    handles = [pool.new_request() for _ in range(2)]
    cache = PagedKVBatchView(handles)
    try:
        with torch.no_grad():
            expected = torch.cat((model(tokens[:1])[:, -2:], model(tokens[1:, :2])), dim=0)
            cache.prepare_append((4, 2))
            with pytest.raises(ValueError, match="shortest active KV-cache query"):
                model(tokens, kv_cache=cache, logits_to_keep=3)
            assert [handle.length for handle in handles] == [0, 0]
            cache.prepare_append((4, 2))
            actual = model(tokens, kv_cache=cache, logits_to_keep=2)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        assert [handle.length for handle in handles] == [4, 2]
    finally:
        for handle in handles:
            handle.close()


def test_default_config_uses_full_attention_baseline():
    cfg = GPTConfig()

    assert cfg.attention_pattern == "full"
    assert cfg.local_attention_window == 0
    assert cfg.global_attention_tokens == 0
    cfg.validate()


def test_local_global_attention_must_be_explicit_and_consistent():
    _tiny_config(
        attention_pattern="local_global_tokens",
        local_attention_window=4,
        global_attention_tokens=1,
    ).validate()

    with pytest.raises(ValueError, match="global_attention_tokens is only valid"):
        _tiny_config(attention_pattern="full", global_attention_tokens=1).validate()


def test_removed_experimental_config_fields_are_absent():
    cfg = _tiny_config()
    removed = {
        "mtp_num_predictions",
        "hierarchical_chunk_size",
        "hierarchical_summary_tokens",
        "hierarchical_global_layers",
        "hierarchical_multiscale",
        "attention_register_tokens",
        "qk_scale",
    }

    assert not removed & set(cfg.__dict__)
    for field in removed:
        with pytest.raises(TypeError, match="unexpected keyword"):
            _tiny_config(**{field: 1})


def test_removed_auxiliary_forward_options_are_absent():
    model = GPT(_tiny_config())
    model.init_weights()
    idx = torch.tensor([[1, 2, 3, 4]])

    with pytest.raises(TypeError, match="unexpected keyword"):
        model(idx, idx, mtp_loss_weight=0.1)
    with pytest.raises(TypeError, match="unexpected keyword"):
        model(idx, idx, summary_reconstruction_loss_weight=0.1)
    with pytest.raises(TypeError, match="unexpected keyword"):
        model(idx, idx, return_loss_components=True)


def test_checkpoint_config_rejects_removed_fields_without_migration():
    config = GPTConfig()
    raw = config.__dict__ | {"mtp_num_predictions": 1}

    with pytest.raises(ValueError, match="Unknown GPTConfig fields: mtp_num_predictions"):
        normalize_gpt_config_dict(raw)


def test_forward_rejects_token_ids_outside_real_vocab():
    model = GPT(_tiny_config())
    model.init_weights()

    with pytest.raises(ValueError, match="idx token id is outside"):
        model(torch.tensor([[1, 2, 32]]))
    with pytest.raises(ValueError, match="target token id is outside"):
        model(torch.tensor([[1, 2, 3]]), torch.tensor([[1, -100, 3]]))


def test_forward_rejects_narrow_kv_cache_lengths():
    model = GPT(_tiny_config())
    model.init_weights()
    cache = KVCache(
        batch_size=1,
        num_heads=model.config.n_kv_head,
        seq_len=model.config.sequence_len,
        head_dim=model.config.n_embd // model.config.n_head,
        num_layers=model.config.n_layer,
        device=torch.device("cpu"),
        dtype=model.compute_dtype,
    )
    cache.cache_seqlens = cache.cache_seqlens.to(dtype=torch.int16)

    with pytest.raises(TypeError, match="cache_seqlens must contain int32 or int64"):
        model(torch.tensor([[1]]), kv_cache=cache)


def test_flash_attention_rejects_narrow_cache_lengths():
    q = torch.randn(1, 1, 2, 4)
    k = torch.randn(1, 1, 2, 4)
    v = torch.randn(1, 1, 2, 4)
    k_cache = torch.zeros(1, 4, 2, 4)
    v_cache = torch.zeros(1, 4, 2, 4)
    cache_seqlens = torch.zeros(1, dtype=torch.int16)

    with pytest.raises(TypeError, match="cache_seqlens must contain int32 or int64"):
        flash_attn.flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            k=k,
            v=v,
            cache_seqlens=cache_seqlens,
            causal=True,
        )


def test_forward_default_loss_matches_full_baseline():
    torch.manual_seed(2468)
    model = GPT(_tiny_config())
    model.init_weights()
    model.train()
    idx = torch.tensor([[1, 2, 3, 4]])
    targets = torch.tensor([[2, 3, 4, 5]])

    default_loss = model(idx, targets)
    full_loss = model(idx, targets, loss_impl="full")

    torch.testing.assert_close(default_loss, full_loss)


def test_causal_logits_do_not_depend_on_future_tokens():
    torch.manual_seed(1234)
    model = GPT(_tiny_config(sequence_len=12))
    model.init_weights()
    model.eval()

    prefix = torch.tensor([[1, 2, 3, 4]])
    tokens_a = torch.cat((prefix, torch.tensor([[5, 6, 7, 8]])), dim=1)
    tokens_b = torch.cat((prefix, torch.tensor([[9, 10, 11, 12]])), dim=1)

    with torch.no_grad():
        logits_a = model(tokens_a)
        logits_b = model(tokens_b)

    torch.testing.assert_close(logits_a[:, : prefix.size(1), :], logits_b[:, : prefix.size(1), :])


def test_kv_cache_decode_matches_full_forward():
    torch.manual_seed(5678)
    cfg = _tiny_config(sequence_len=12)
    model = GPT(cfg)
    model.init_weights()
    model.eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])

    with torch.no_grad():
        full_logits = model(tokens)
        cache = KVCache(
            batch_size=1,
            num_heads=cfg.n_kv_head,
            seq_len=cfg.sequence_len,
            head_dim=cfg.n_embd // cfg.n_head,
            num_layers=cfg.n_layer,
            device=tokens.device,
            dtype=model.compute_dtype,
        )
        decode_logits = []
        for position in range(tokens.size(1)):
            decode_logits.append(
                model(
                    tokens[:, position : position + 1],
                    kv_cache=cache,
                    logits_to_keep=1,
                )
            )

    torch.testing.assert_close(full_logits, torch.cat(decode_logits, dim=1), rtol=1e-4, atol=1e-4)
