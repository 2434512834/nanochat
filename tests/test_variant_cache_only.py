"""Intermediate chunks must publish every variant's state without a final readout."""
from contextlib import nullcontext

import pytest
import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig


def _case(*, n_layer=4, latent=None, device="cpu", **options):
    torch.manual_seed(193)
    dtype = "bfloat16" if device == "cuda" else "float32"
    cfg = GPTConfig(n_layer=n_layer, n_head=4, n_kv_head=4, n_embd=32, sequence_len=80,
                    vocab_size=64, compute_dtype=dtype, window_pattern="L", **options)
    model = GPT(cfg).to(device).eval()
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    model.smear_lambda.fill_(0.4)
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.08)
        torch.nn.init.normal_(block.mlp.c_proj.weight, std=0.05)
    layout = model.kv_cache_options()
    if latent is not None:
        layout["latent"] = latent
    ref, fast = [KVCache(2, 4, 80, 8, n_layer, device, model.compute_dtype, **layout) for _ in range(2)]
    return model, ref, fast, torch.randint(64, (2, 80), device=device)


def _same_state(ref, fast):
    assert ref.state_owner is fast.state_owner
    assert not ref.pending_hybrid and not fast.pending_hybrid
    for key in ("cache_seqlens", "k_cache", "v_cache", "prev_embedding", "hybrid"):
        torch.testing.assert_close(getattr(fast, key), getattr(ref, key), rtol=0, atol=0)


@pytest.mark.parametrize("options", [
    pytest.param(dict(use_mla=True), id="mla-latent"),
    pytest.param(dict(use_mla=True, latent=False), id="mla-expanded"),
    pytest.param(dict(dsa_top_k=3), id="dsa"),
    pytest.param(dict(dsa_top_k=3, dsa_mla=True), id="dsa-mla"),
    pytest.param(dict(attention_variant="gated-dsa+indexcache", sparse_budget=3), id="gated-dsa"),
    pytest.param(dict(attention_variant="gdn"), id="gdn"),
    pytest.param(dict(attention_variant="gdp"), id="gdp"),
    pytest.param(dict(attention_variant="kda+dsa", sparse_budget=3), id="kda+dsa"),
    pytest.param(dict(attention_variant="kda+gated-mla"), id="kda+gated-mla"),
    pytest.param(dict(attention_variant="gdp+sparse-mqa", sparse_budget=3), id="gdp+sparse-mqa"),
    pytest.param(dict(qsa_budget=8), id="gdn+qsa"),
    *[pytest.param(dict(attention_variant="csa2", n_layer=4 + mode, sparse_budget=3),
                   id=f"csa2-mode{mode}") for mode in range(3)],
])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="requires CUDA BF16"))])
@torch.inference_mode()
def test_variant_cache_only_prefill(options, device, monkeypatch):
    with torch.cuda.stream(torch.cuda.Stream()) if device == "cuda" else nullcontext():
        _check_chunks(_case(device=device, **options), monkeypatch)


def _check_chunks(case, monkeypatch):
    model, ref, fast, ids = case
    last = model.transformer.h[-1]

    def unused(*args, **kwargs):
        pytest.fail("discarded final projection or MLP was executed")

    # Complete a pending QSA group, then cross the parallel recurrence boundary.
    for chunk in ids[:, :71].split([3, 1, 67], 1):
        model(chunk, kv_cache=ref)
        with monkeypatch.context() as patch:
            patch.setattr(last.attn.c_proj, "forward", unused)
            patch.setattr(last.mlp, "forward", unused)
            assert model(chunk, kv_cache=fast, logits_mode="none") is None
        _same_state(ref, fast)
    for chunk in ids[:, 71:].split([8, 1], 1):
        a, b = [model(chunk, kv_cache=cache, logits_mode="last") for cache in (ref, fast)]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        _same_state(ref, fast)


@torch.inference_mode()
def test_final_dsa_observer_still_sees_cached_queries():
    model, _, fast, ids = _case(dsa_top_k=3)
    observed = []
    last = model.transformer.h[-1].attn
    last.observer = lambda layer, x, q, k, mask: observed.append((q.size(1), k.size(1)))
    model(ids[:, :3], kv_cache=fast, logits_mode="none")
    model(ids[:, 3:8], kv_cache=fast, logits_mode="none")
    assert observed == [(3, 3), (5, 8)]


@torch.inference_mode()
def test_index_refresh_preserves_hooks_on_previous_selector():
    model, _, cache, ids = _case(attention_variant="gated-dsa+indexcache",
                                  sparse_budget=3, index_refresh_threshold=1.)
    seen = []
    selector = model.transformer.h[-2].attn.index_q
    with selector.register_forward_hook(lambda m, args, out: seen.append(args[0].ndim)):
        model(ids[:, :8], kv_cache=cache, logits_mode="none")
    # The previous selector handles a full batch and then the rows to refresh.
    assert seen == [3, 2]


@torch.inference_mode()
def test_failed_qsa_hook_does_not_publish_pending_groups():
    model, ref, fast, ids = _case(qsa_budget=8)
    model(ids[:, :3], kv_cache=ref)
    model(ids[:, :3], kv_cache=fast, logits_mode="none")

    def fail(*args):
        raise RuntimeError("hook failed")

    with model.transformer.h[-1].mlp.register_forward_pre_hook(fail):
        with pytest.raises(RuntimeError, match="hook failed"):
            model(ids[:, 3:8], kv_cache=fast, logits_mode="none")
    assert fast.get_pos() == 3
    torch.testing.assert_close(fast.hybrid, ref.hybrid, rtol=0, atol=0)
    model(ids[:, 3:8], kv_cache=ref)
    model(ids[:, 3:8], kv_cache=fast, logits_mode="none")
    _same_state(ref, fast)
