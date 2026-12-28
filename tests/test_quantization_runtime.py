import pytest
import torch
from nanochat.quantization.cache import make_cache, row_bytes
from nanochat.quantization import QuantizationConfig
from nanochat.quantization.codec import encode
from nanochat.quantization.linear import Packed
from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine
from test_quantization_native import model


def config(mode, group):
    native = mode == "native"
    return QuantizationConfig(
        enabled=True, method="rtn", compute_dtype="bfloat16",
        weight_dtype="int8" if native else "int4", group_size=group,
        activation_dtype="int8" if native else "none",
        granularity="channel" if native else "group", backend=mode,
    )


@pytest.mark.parametrize("kind", ["none", "int8", "int4", "e4m3"])
@torch.inference_mode()
def test_growth(kind):
    m, _ = model()
    ids = torch.arange(10)[None]
    stride = row_bytes(m.config, kind, m.compute_dtype)
    cache = make_cache(m, 1, 3, kind, growth_budget=4 + stride * 13)
    m(ids[:, :3], kv_cache=cache)
    old = cache.k_cache.clone()
    expected = make_cache(m, 1, 10, kind)
    m(ids[:, :3], kv_cache=expected)
    actual = m(ids[:, 3:], kv_cache=cache)
    assert cache.max_seq_len == 10
    assert torch.equal(cache.k_cache[:, :, :3], old)
    assert torch.equal(actual, m(ids[:, 3:], kv_cache=expected))
    with pytest.raises(MemoryError):
        m(ids[:, :1], kv_cache=cache)
    assert cache.validate_layout() == 10
    cache.reset()
    assert cache.validate_layout() == 0
    with pytest.raises(MemoryError):
        make_cache(m, 1, 3, kind, growth_budget=3 * stride)
    if kind != "none":
        cache.ks = cache.ks[:, :, :1]
        with pytest.raises(ValueError, match="layout"):
            cache.validate_layout()


@pytest.mark.parametrize("kind", ["int4", "int8", "e4m3"])
@torch.inference_mode()
def test_schedule(kind):
    m, tok = model()
    engine = Engine(m, tok)

    def run(count, requests, cancel=False):
        queue = ContinuousBatch(
            engine, count, prefill_chunk_size=2, kv_dtype=kind, pool_bytes=100000
        )
        keys = [queue.submit(tokens, 5) for tokens in requests]
        output = {key: [] for key in keys}
        assert not queue.tick()
        if cancel:
            queue.cancel(keys[-1])
            keys.pop()
        while queue.active or queue.pending:
            for event in queue.tick():
                output[event.request_id].append(event.token_id)
        assert not queue.take_errors()
        assert all(output[key] for key in keys)
        assert queue.pooled_bytes <= queue.pool_bytes
        return [output[k] for k in keys]

    prompts = [[7, 9, 10, 13], [4, 5, 20, 21], [8, 7, 6, 5]]
    assert run(3, prompts, True) == [run(1, [prompt])[0] for prompt in prompts[:2]]


def test_fail_closed():
    c = config("fused", 32)
    op = Packed(c, 32, encode(torch.randn(16, 32), c)).eval()
    with pytest.raises(ValueError, match="width"):
        op(torch.randn(2, 33))
    with pytest.raises(ValueError, match="CUDA"):
        op.prepare_decode()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize(
    "mode,width,rows", [("native", 128, 64), ("fused", 513, 37), ("fused", 2048, 64)]
)
@torch.inference_mode()
def test_prepared(mode, width, rows):
    torch.manual_seed(42)
    c = config(mode, 32)
    op = Packed(c, width, encode(torch.randn(rows, width, device="cuda"), c)).eval()
    x = torch.randn(1, width * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
    initial = op(x)
    codes = op.codes.clone()
    op.prepare_decode()
    assert torch.equal(codes, op.codes)
    if mode == "native":
        assert op.codes.T.is_contiguous()
        assert torch.equal(initial, op(x))
    else:
        expected = torch.nn.functional.linear(
            x.float(), op.unpack(dtype=x.dtype).float()
        ).to(x.dtype)
        torch.testing.assert_close(op(x), expected)


@torch.inference_mode()
def test_dense_prompt_keeps_packed_history():
    from nanochat.quantization.cache import PackedCache

    m, _ = model()
    a, b = [PackedCache(m, 1, 10, "int4", block=True) for _ in range(2)]
    width = m.config.attention_head_dim
    x, y = torch.randn(2, 1, 5, m.config.n_kv_head, width)
    k, v = a.store_quantized(0, x, y, 0, dense_prefill=True)
    assert k is x and v is y
    b.store_quantized(0, x, y, 0)
    for u, w in zip(
        a.store_quantized(0, y, x, 5, dense_prefill=True),
        b.store_quantized(0, y, x, 5),
        strict=True,
    ):
        assert torch.equal(u, w)
    assert a.ks.shape[-1] == (width + 31) // 32
    assert a.k_cache.shape[-1] == width // 2
    with pytest.raises(ValueError):
        a.store_quantized(0, x, y, 6, dense_prefill=True)
