"""Same-weight full, chunked, and token decode gate for Qwen4 text.

Passing this test establishes local path consistency, not parity with the
official Transformers implementation.
"""
import torch
from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig

LOCAL_ABS_TOL = 2e-5
LOCAL_REL_TOL = 2e-4

def _run(model, tokens, chunks):
    layers = [[] for _ in model.transformer.h]
    handles = [block.register_forward_hook(
        lambda _module, _input, output, index=index: layers[index].append(output.detach().clone())
    ) for index, block in enumerate(model.transformer.h)]
    try:
        if chunks is None:
            logits = model(tokens)
        else:
            cache = KVCache(
                batch_size=tokens.size(0), num_heads=model.config.n_kv_head,
                seq_len=model.config.sequence_len, head_dim=model.config.attention_head_dim,
                num_layers=model.config.n_layer, device=tokens.device, dtype=torch.float32,
                kv_layers=model.kv_cache_layers(),
            )
            logits = torch.cat([model(part, kv_cache=cache) for part in tokens.split(chunks, dim=1)], dim=1)
    finally:
        for handle in handles:
            handle.remove()
    return logits, [torch.cat(parts, dim=1) for parts in layers]

def _check(name, actual, expected):
    assert actual.shape == expected.shape, f"{name}: {actual.shape} != {expected.shape}"
    difference = (actual - expected).abs()
    max_abs = difference.max().item()
    max_rel = (difference / expected.abs().clamp_min(1e-8)).max().item()
    print(f"{name}: max_abs={max_abs:.9g}, max_rel={max_rel:.9g}")
    torch.testing.assert_close(actual, expected, atol=LOCAL_ABS_TOL, rtol=LOCAL_REL_TOL)

def test_qwen4_local_full_chunked_and_token_decode_hidden_and_logits():
    torch.manual_seed(20261220)
    arguments = dict(
        n_layer=4, n_embd=32, n_head=4, n_kv_head=2,
        sequence_len=32, vocab_size=64, compute_dtype="float32",
        text_profile="qwen4", attention_layout="grouped-qsa", qsa_budget=8, qsa_index_dim=8, qsa_rope_dim=4,
        ffn_activation="swiglu", qwen_gated_streams=True,
        experts=4, expert_top_k=2, shared_expert=True, ngram_buckets=37,
        qsa_reference_graph=True,
    )
    config = GPTConfig(**arguments)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    model.eval()
    tokens = torch.randint(1, config.vocab_size, (1, 19))
    with torch.no_grad():
        full_logits, full_layers = _run(model, tokens, None)
        chunk_logits, chunk_layers = _run(model, tokens, [4, 3, 5, 7])
        token_logits, token_layers = _run(model, tokens, [1] * tokens.size(1))
    for route, logits, layers in (("chunked", chunk_logits, chunk_layers),
                                  ("token", token_logits, token_layers)):
        for index, (actual, expected) in enumerate(zip(layers, full_layers)):
            _check(f"{route}.layer_{index}", actual, expected)
        _check(f"{route}.logits", logits, full_logits)





