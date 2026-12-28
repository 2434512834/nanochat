"""Inference cost estimates must reflect the Engine's token KV layout."""

import pytest
import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig
from eval import infer_bench


def _model_and_cache(**route):
    config = GPTConfig(n_head=4, n_embd=32, sequence_len=8, vocab_size=64,
                       **({"n_layer": 4, "n_kv_head": 4, "compute_dtype": "float32"} | route))
    model = GPT(config).eval()
    cache = KVCache(2, config.n_kv_head, config.sequence_len, config.attention_head_dim,
                    config.n_layer, "cpu", model.compute_dtype, **model.kv_cache_options())
    return model, cache


@pytest.mark.parametrize(("route", "layers"), [
    (dict(attention_variant="gdn"), ()),
    (dict(attention_variant="gdp"), ()),
    (dict(attention_variant="kda+dsa"), (3,)),
    (dict(attention_variant="kda+gated-mla"), (3,)),
    (dict(attention_variant="gdp+sparse-mqa"), (3,)),
    (dict(qsa_budget=8, text_profile="qwen4", attention_layout="grouped-qsa", n_layer=8, compute_dtype="bfloat16"), (3, 7)),
    (dict(n_kv_head=2, compute_dtype="bfloat16"), (0, 1, 2, 3)),
    (dict(use_mla=True), (0, 1, 2, 3)),
])
def test_token_kv_matches_engine_allocation(route, layers):
    model, cache = _model_and_cache(**route)
    assert cache.kv_layers == layers
    allocated = cache.k_cache.nbytes + cache.v_cache.nbytes
    assert model.kv_bytes_per_token() * cache.batch_size * cache.max_seq_len == allocated
    for length in (0, 1, cache.max_seq_len):
        assert model.kv_read_bytes(length) == length * model.kv_bytes_per_token()


@pytest.mark.parametrize(("route", "indexed"), [
    (dict(dsa_top_k=3, dsa_index_pattern="FFSSS"), {0, 1}),
    (dict(attention_variant="kda+dsa", text_profile="kimi-pro", attention_last_readout="readout",
          sparse_budget=3), {3, 4}),
])
@torch.inference_mode()
def test_latent_dsa_counts_only_stored_indices(route, indexed):
    model, cache = _model_and_cache(**route, n_layer=5, dsa_mla=True, dsa_index_dim=7)
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    model(torch.arange(16).view(2, 8), kv_cache=cache, logits_mode="none")
    assert indexed == set(cache.kv_layers).intersection(cache.hybrid)
    allocated = cache.k_cache.nbytes + cache.v_cache.nbytes
    allocated += sum(cache.hybrid[layer][0].nbytes for layer in indexed)
    assert model.kv_bytes_per_token() * cache.batch_size * cache.max_seq_len == allocated
    assert model.kv_read_bytes(cache.max_seq_len) * cache.batch_size == allocated


def test_benchmark_row_bound_needs_per_token_kv():
    recurrent, _ = _model_and_cache(attention_variant="gdn")
    assert infer_bench.kv_row_upper_bound(1024, 128, recurrent.kv_bytes_per_token(), 8) is None
    assert infer_bench.kv_row_upper_bound(1024, 128, 16, 8) == 7
    assert infer_bench.kv_row_upper_bound(1024, 129, 16, 8) == 6
    assert infer_bench.kv_row_upper_bound(1024, 2048, 16, 8) == 0
