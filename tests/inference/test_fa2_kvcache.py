"""Exercise the real CUDA FA2 entrypoint and its portable dispatch contract."""

from types import SimpleNamespace

import pytest
import torch

from chat.kv_cache import KVPagePool, PagedKVBatchView
from nanochat.model import flash_attention as attention
from nanochat.model.gpt import GPT
from nanochat.model.gpt_config import GPTConfig


def require_fa2(dtype, head_dim=64):
    device = torch.device("cuda")
    reason = attention.fa2_kvcache_ineligibility(device=device, dtype=dtype, head_dim=head_dim, page_size=256)
    if reason:
        pytest.skip(reason)
    return device


@pytest.mark.gpu
@pytest.mark.parametrize(("dtype", "heads", "kv_heads", "dim", "window", "atol"), [
    (torch.float16, 4, 4, 64, (-1, -1), 0.003),
    (torch.bfloat16, 6, 3, 64, (-1, -1), 0.016),
    (torch.float16, 8, 2, 128, (127, 0), 0.003),
])
@torch.inference_mode()
def test_fa2_cuda_paged_append_matches_sdpa(dtype, heads, kv_heads, dim, window, atol):
    device = require_fa2(dtype, dim)
    rng = torch.Generator(device=device).manual_seed(4318)
    physical = torch.tensor([[5, 1, 7, 0], [3, 2, 6, 4]], device=device, dtype=torch.int32)
    reference = tuple(torch.zeros((8, 256, kv_heads, dim), dtype=dtype, device=device) for _ in range(2))
    actual = tuple(tensor.clone() for tensor in reference)
    pos = 0
    for width in (255, 1, 1, 255, 1, 254, 1, 1, 31, 1):
        q = torch.randn((2, width, heads, dim), dtype=dtype, device=device, generator=rng)
        k, v = (torch.randn((2, width, kv_heads, dim), dtype=dtype, device=device, generator=rng) for _ in range(2))
        end = pos + width
        page_table = physical.masked_fill(torch.arange(4, device=device) * 256 >= end, -1)
        seqlens = torch.full((2,), pos, device=device, dtype=torch.int32)
        kwargs = dict(k=k, v=v, cache_seqlens=seqlens, page_table=page_table, max_cache_length=end,
                      causal=True, window_size=window)
        with attention.attention_backend("sdpa"):
            expected = attention.flash_attn_with_kvcache(q, *reference, **kwargs)
        with attention.attention_backend("fa2"), attention.trace_attention_dispatch() as routes:
            output = attention.flash_attn_with_kvcache(q, *actual, **kwargs)
        assert routes == {"paged_fa2"}
        torch.testing.assert_close(output, expected, atol=atol, rtol=atol)
        for written, expected_cache in zip(actual, reference, strict=True):
            torch.testing.assert_close(written, expected_cache, atol=0, rtol=0)
        assert seqlens.tolist() == [pos, pos]
        pos = end


@pytest.mark.gpu
@torch.inference_mode()
def test_fa2_model_logits_and_prefix_copy_on_write():
    dtype = torch.bfloat16
    device = require_fa2(dtype)
    torch.manual_seed(9182)
    with torch.device(device):
        model = GPT(GPTConfig(sequence_len=512, vocab_size=128, n_layer=2, n_head=6, n_kv_head=3, n_embd=384))
        model.compute_dtype = dtype
        model.init_weights(embedding_dtype=torch.float32)
    model.eval().optimize_for_inference(dtype=dtype)
    context = [[x % 128 for x in range(255)]]

    def run(backend):
        pool = KVPagePool(num_layers=2, num_pages=8, page_size=256, num_kv_heads=3,
                          head_dim=64, device=device, dtype=dtype)
        parent = pool.new_request()
        logits = []

        def append(handles, rows):
            batch = PagedKVBatchView(handles)
            batch.prepare_append(len(rows[0]))
            inputs = torch.tensor(rows, device=device)
            logits.append(model(inputs, kv_cache=batch).float())

        with attention.attention_backend(backend), attention.trace_attention_dispatch() as routes:
            append([parent], context)
            parent_page = parent.page_ids[0]
            original = tuple(tensor[parent_page].clone() for tensor in pool.physical_blocks(0))
            children = [parent.fork(), parent.fork()]
            try:
                append(children, [[3, 7], [5, 11]])
                append(children, [[13], [17]])
                append([children[0]], [[19]])
                assert [child.length for child in children] == [259, 258]
                assert len({parent_page, *(child.page_ids[0] for child in children)}) == 3
                for cache, saved in zip(pool.physical_blocks(0), original, strict=True):
                    torch.testing.assert_close(cache[parent_page], saved, rtol=0, atol=0)
                assert pool.page_refcount(parent_page) == 1
            finally:
                for child in children:
                    child.close()
                parent.close()
        assert pool.allocated_pages == 0
        assert routes == {f"paged_{backend}"}
        return logits

    for actual, expected in zip(run("fa2"), run("sdpa"), strict=True):
        torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.025)
        a, b = actual[:, -1], expected[:, -1]
        margin = b.topk(2).values.diff().abs().min().item()
        assert torch.equal(a.argmax(-1), b.argmax(-1)), f"min reference top-1/2 margin={margin}"


@pytest.mark.gpu
@torch.inference_mode()
def test_fa2_auto_preserves_ragged_and_small_page_fallback(monkeypatch):
    device = require_fa2(torch.float16)
    q = torch.zeros((2, 2, 4, 64), dtype=torch.float16, device=device)
    new = q[:, :, :2].contiguous()
    seqlens = torch.zeros(2, dtype=torch.int32, device=device)
    page_table = torch.tensor([[0], [1]], dtype=torch.int32, device=device)

    def invoke(page_size, query_lengths=None):
        cache = tuple(torch.zeros((2, page_size, 2, 64), dtype=q.dtype, device=device) for _ in range(2))
        return attention.flash_attn_with_kvcache(q, *cache, k=new, v=new, causal=True,
                                                cache_seqlens=seqlens, page_table=page_table,
                                                query_lengths=query_lengths)

    monkeypatch.setattr(attention, "HAS_FA3", False)
    monkeypatch.delenv("NANOCHAT_ENABLE_FA2_KVCACHE", raising=False)
    with attention.attention_backend("auto"), attention.trace_attention_dispatch() as routes:
        invoke(256)
    assert routes == {"paged_sdpa"}
    monkeypatch.setenv("NANOCHAT_ENABLE_FA2_KVCACHE", "1")
    with attention.attention_backend("auto"), attention.trace_attention_dispatch() as routes:
        invoke(256)
        invoke(256, (2, 1))
        invoke(128)
    assert routes == {"paged_fa2", "ragged_paged_sdpa", "paged_sdpa"}
    with attention.attention_backend("fa2"):
        with pytest.raises(RuntimeError, match="multiple of 256"):
            invoke(128)
        with pytest.raises(RuntimeError, match="ragged query lengths"):
            invoke(256, (2, 1))


def test_forced_fa2_rejects_cpu_and_auto_uses_sdpa(monkeypatch):
    native = SimpleNamespace(flash_attn_with_kvcache=lambda *args, **kwargs: pytest.fail("unexpected native call"))
    monkeypatch.setattr(attention, "_fa2", native)
    monkeypatch.setattr(attention, "HAS_FA2", True)
    monkeypatch.setenv("NANOCHAT_ENABLE_FA2_KVCACHE", "1")
    q = torch.zeros((1, 1, 2, 64), dtype=torch.float16)
    cache = tuple(torch.zeros((1, 256, 2, 64), dtype=q.dtype) for _ in range(2))
    metadata = dict(k=q, v=q, cache_seqlens=torch.zeros(1, dtype=torch.int32),
                    page_table=torch.zeros((1, 1), dtype=torch.int32), max_cache_length=1)
    with attention.attention_backend("auto"), attention.trace_attention_dispatch() as routes:
        attention.flash_attn_with_kvcache(q, *cache, **metadata)
    assert routes == {"paged_sdpa"}
    with attention.attention_backend("fa2"), pytest.raises(RuntimeError, match="requires CUDA"):
        attention.flash_attn_with_kvcache(q, *cache, **metadata)
