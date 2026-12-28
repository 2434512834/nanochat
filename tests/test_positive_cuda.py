"""WSL CUDA diagnostics. Run with pytest -s to retain the paired measurements."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import pytest
import torch

from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from test_engine import ByteTokenizer
from eval.paired_compare import paired_stats

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("bits", [4, 8])
def test_weight_only_roundtrip(bits, tmp_path):
    # Explicit ATen calls: unsupported kernels must fail instead of benchmarking a fallback.
    gen = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(16, 1024, device="cuda", generator=gen).bfloat16()
    w = torch.randn(1024, 1024, device="cuda", generator=gen)
    groups = w.reshape(1024, -1, 128 if bits == 4 else 1024)
    scale = (groups.abs().amax(-1) / (2**(bits-1)-1)).bfloat16()
    q = (groups / scale.float().unsqueeze(-1)).round().to(torch.int8).reshape_as(w)
    reference = (q.reshape_as(groups).float() * scale.unsqueeze(-1)).reshape_as(w)
    if bits == 4:
        u = (q + 8).byte()
        packed = torch.ops.aten._convert_weight_to_int4pack((u[:, ::2] << 4) | u[:, 1::2], 8)
        params = torch.stack((scale, torch.zeros_like(scale)), -1).transpose(0, 1).contiguous()
        def kernel(a, b):
            return torch.ops.aten._weight_int4pack_mm(x, a, 128, b)
    else:
        packed, params = q, scale.flatten()
        def kernel(a, b):
            return torch.ops.aten._weight_int8pack_mm(x, a, b)
    path = tmp_path / "weights.pt"
    torch.save((packed.cpu(), params.cpu()), path)
    loaded = torch.load(path, weights_only=True, map_location="cuda")
    out = kernel(*loaded).float()
    expected = x.float() @ reference.T
    full = x.float() @ w.T
    error = (out - expected).norm() / expected.norm()
    assert error < 0.015
    print(bits, "bits, bytes", sum(t.nbytes for t in loaded), "kernel relative error",
          error.item(), "vs fp32", ((out-full).norm()/full.norm()).item())


def test_concurrent_prefix_ab():
    torch.manual_seed(42)
    model = GPT(GPTConfig(sequence_len=512, vocab_size=256, n_layer=3, n_head=4,
                          n_kv_head=2, n_embd=256, window_pattern="L", compute_dtype="bfloat16")).cuda().eval()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    engine = Engine(model, ByteTokenizer(), prefix_cache_bytes=8 << 20)
    cache = engine.prefix_cache

    def request(i, enabled):
        return engine.generate_batch([1, 2, 3, 4]*96 + [10+i], temperature=0, max_tokens=3,
                                     cache_scope=str(i % 2) if enabled else None)

    for workers in (1, 4):
        cache.clear()
        with ThreadPoolExecutor(workers) as pool:
            def batch(enabled):
                start = perf_counter()
                outputs = list(pool.map(lambda i: request(i, enabled), range(8)))
                torch.cuda.synchronize()
                return outputs, 1000*(perf_counter()-start)

            expected, _ = batch(False)
            assert batch(True)[0] == expected
            assert len(cache.entries) == 2
            times = [[], []]
            for i in range(12):
                for enabled in (i % 2, 1 - i % 2):
                    outputs, ms = batch(enabled)
                    assert outputs == expected
                    times[enabled].append(ms)
            print(torch.cuda.get_device_name(), workers, "workers, 8 requests ms",
                  paired_stats(list(zip(*times))))
    hits = cache.hits
    model.load_state_dict(model.state_dict())
    assert request(0, True) == request(0, False)
    assert cache.hits == hits
