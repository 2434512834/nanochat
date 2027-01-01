"""Intermediate dense prefill must publish exactly the same state as full forward."""
import pytest
import torch

from nanochat.engine import KVCache
from nanochat.flash_attention import SDPA, TORCH_FA2, flash_attn_with_kvcache
from nanochat.gpt import GPT, GPTConfig


def dense_model(kv=2, device="cpu", dtype="float32"):
    torch.manual_seed(219)
    model = GPT(GPTConfig(n_layer=3, n_head=4, n_kv_head=kv, n_embd=64, sequence_len=64,
                          vocab_size=128, window_pattern="SSL", short_window=4,
                          compute_dtype=dtype, embedding_precision="C", smear=True)).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.02)
    return model.eval()


def cache_for(model):
    cfg = model.config
    return KVCache(2, cfg.n_kv_head, 64, cfg.attention_head_dim, cfg.n_layer,
                   model.get_device(), model.compute_dtype, **model.kv_cache_options())


def assert_same_state(a, b):
    assert a.get_pos() == b.get_pos()
    assert a.state_owner is b.state_owner
    for key in ("prev_embedding", "k_cache", "v_cache", "cache_seqlens"):
        torch.testing.assert_close(getattr(a, key), getattr(b, key), rtol=0, atol=0)


@pytest.mark.parametrize("kv", [2, 4])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@torch.inference_mode()
def test_intermediate_chunks_only_compute_required_outputs(kv, dtype, device, monkeypatch):
    if device == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    model = dense_model(kv, device, dtype)
    ref, fast = cache_for(model), cache_for(model)
    ids = torch.randint(128, (2, 64), device=device)
    last = model.transformer.h[-1]
    sdpa = torch.nn.functional.scaled_dot_product_attention
    lengths = []

    def trace(q, k, v, **kwargs):
        lengths.append(k.size(-2))
        return sdpa(q, k, v, **kwargs)

    def unused(*args, **kwargs):
        pytest.fail("intermediate chunk computed a discarded final output")

    for chunk in ids[:, :47].split([11, 1, 17, 18], 1):
        model(chunk, kv_cache=ref)
        lengths.clear()
        with monkeypatch.context() as patch:
            patch.setattr(torch.nn.functional, "scaled_dot_product_attention", trace)
            patch.setattr(last.attn.c_proj, "forward", unused)
            patch.setattr(last.mlp, "forward", unused)
            assert model(chunk, kv_cache=fast, logits_mode="none") is None
        assert len(lengths) == 2
        assert_same_state(ref, fast)
    for chunk in ids[:, 47:].split([15, 1, 1], 1):
        a, b = [model(chunk, kv_cache=c, logits_mode="last") for c in (ref, fast)]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert_same_state(ref, fast)


@torch.inference_mode()
def test_intermediate_chunk_respects_hooks_and_retry():
    model = dense_model()
    ids = torch.randint(128, (2, 16))
    ref, fast = cache_for(model), cache_for(model)
    for chunk in ids.split(8, 1):
        model(chunk, kv_cache=ref)
    model(ids[:, :8], kv_cache=fast, logits_mode="none")
    before = fast.prev_embedding.clone()

    def fail(*args):
        raise RuntimeError("observer failed")

    with model.transformer.h[-1].mlp.c_proj.register_forward_pre_hook(fail):
        with pytest.raises(RuntimeError, match="observer failed"):
            model(ids[:, 8:], kv_cache=fast, logits_mode="none")
    assert fast.get_pos() == 8
    assert torch.equal(before, fast.prev_embedding)
    model(ids[:, 8:], kv_cache=fast, logits_mode="none")
    assert_same_state(ref, fast)


@torch.inference_mode()
def test_store_only_validates_before_writing():
    q = torch.randn(2, 1, 4, 16)
    k, v = torch.randn(2, 2, 1, 2, 16)
    kc, vc = torch.zeros(2, 2, 8, 2, 16)
    pos = torch.tensor([7, 7], dtype=torch.int32)
    for keys, values, backend in [(None, None, SDPA), (k, v, TORCH_FA2), (k, v.double(), SDPA)]:
        with pytest.raises(ValueError):
            flash_attn_with_kvcache(q, kc, vc, keys, values, pos, backend=backend, _store_only=True)
        assert kc.count_nonzero() == vc.count_nonzero() == 0
    assert flash_attn_with_kvcache(q, kc, vc, k, v, pos, backend=SDPA, _store_only=True) is None
    assert torch.equal(kc[:, 7:], k) and torch.equal(vc[:, 7:], v)
    assert (pos == 7).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_store_only_side_stream_graph():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.randn(2, 8, 4, 16, device="cuda", dtype=torch.bfloat16)
        k, v = torch.randn(2, 2, 8, 2, 16, device="cuda", dtype=q.dtype)
        kc, vc = torch.full((2, 2, 64, 2, 16), torch.nan, device="cuda", dtype=q.dtype)
        pos = torch.full((2,), 48, device="cuda", dtype=torch.int32)

        def write():
            flash_attn_with_kvcache(q, kc, vc, k, v, pos, backend=SDPA,
                                    _validated_pos=48, _store_only=True)

        write()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            write()
        for _ in range(2):
            k.normal_()
            v.normal_()
            graph.replay()
            for src, dst in ((k, kc), (v, vc)):
                assert torch.equal(src, dst[:, 48:56])
                assert dst[:, :48].isnan().all() and dst[:, 56:].isnan().all()
            assert (pos == 48).all()
