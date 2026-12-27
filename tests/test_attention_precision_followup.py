"""Regressions for routing precision and the Differential FP64 contract."""

import pytest
import torch

from nanochat.attention.patterns import ReformerAttention
from nanochat.attention.projections import DifferentialAttention
from nanochat.engine import Engine
from nanochat.gpt import GPTConfig
from test_engine import ByteTokenizer
from test_phase5_attention import _cache, _model


@pytest.mark.parametrize("device,dtype", [("cpu", torch.bfloat16), ("cuda", torch.bfloat16),
                                         ("cuda", torch.float16)])
def test_reformer_hash_matches_independent_dot_products_under_autocast(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = GPTConfig(n_layer=2, n_embd=32, n_head=2, n_kv_head=2, sequence_len=128)
    layer = ReformerAttention(cfg, 0).to(device)
    with torch.no_grad():
        layer.hash_rotations.zero_()
        layer.hash_rotations[0].fill_(1)
        layer.hash_rotations[0, 1::layer.hash_width] += 2**-15
    keys = torch.zeros(2, 2, 128, 16, device=device, dtype=dtype).transpose(1, 2)
    keys[..., 0] = 1
    keys[:, 1::3, :, 0] = -1
    keys[:, 2::3, :, 0] = 0
    torch.set_float32_matmul_precision("high")
    oracle = (keys.cpu().double().unsqueeze(-1) * layer.hash_rotations.cpu().double()).sum(-2)
    oracle = oracle.unflatten(-1, (2, layer.hash_width))
    expected = torch.cat((oracle, -oracle), dim=-1).argmax(-1).transpose(1, 2)
    with torch.autocast(device, dtype=dtype):
        torch.testing.assert_close(layer._buckets(keys).cpu(), expected)
        torch.testing.assert_close(torch.cat([layer._buckets(k) for k in keys.split(17, 1)], 2).cpu(),
                                   expected)
    assert torch.get_float32_matmul_precision() == "high"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_differential_fp64_readout_preserves_precision_and_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = GPTConfig(n_layer=2, n_embd=32, n_head=2, n_kv_head=2, sequence_len=16)
    layer = DifferentialAttention(cfg, 0).to(device=device, dtype=torch.float64)
    gen = torch.Generator(device=device).manual_seed(63)
    x = torch.randn(1, 4, 32, generator=gen, dtype=torch.float64, device=device)
    q, k, v = [torch.randn(1, 4, 2, 16, generator=gen, dtype=torch.float64, device=device, requires_grad=True)
               for _ in range(3)]
    visible = torch.ones(1, 4, 4, dtype=torch.bool, device=device).tril()

    def reference(q, k, v):
        def read(start):
            score = torch.einsum("bthd,bshd->bhts", q[..., start::2], k[..., start::2]) / 8**0.5
            prob = score.masked_fill(~visible[:, None], -torch.inf).softmax(dim=-1)
            return torch.einsum("bhts,bshd->bthd", prob, v)

        a, b, c, d = layer.lambda_vectors.unbind()
        diff = read(0) - ((a * b).sum().exp() - (c * d).sum().exp() + layer.lambda_init) * read(1)
        return (1 - layer.lambda_init) * diff * (diff.square().mean(-1, keepdim=True) + 1e-5).rsqrt()

    def actual(q, k, v):
        return layer.attend(x, q, k, v, None, visible)

    torch.testing.assert_close(actual(q, k, v), reference(q, k, v), rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(actual, (q, k, v), fast_mode=True)
    params = (q, k, v, layer.lambda_vectors)
    left = torch.autograd.grad(actual(q, k, v).square().sum(), params)
    right = torch.autograd.grad(reference(q, k, v).square().sum(), params)
    torch.testing.assert_close(left, right, rtol=1e-11, atol=1e-11)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA projection layouts")
@torch.inference_mode()
def test_reformer_eval_projections_match_fp64_across_prefill_and_decode_shapes():
    torch.set_float32_matmul_precision("high")
    cfg = GPTConfig(n_layer=2, n_embd=128, n_head=4, n_kv_head=4, sequence_len=128)
    layer = ReformerAttention(cfg, 0).cuda().eval()
    rng = torch.Generator(device="cuda").manual_seed(43)
    x = torch.randn(8, 128, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
    projection_weights = (layer.c_q.weight, layer.c_k.weight, layer.c_v.weight)
    expected = [(x.double() @ w.bfloat16().double().t()).bfloat16() for w in projection_weights]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        projected = layer._project_qkv(x)
        chunked = [layer._project_qkv(part) for part in x.split([16, 111, 1], dim=1)]
    for i, (got, reference) in enumerate(zip(projected, expected)):
        torch.testing.assert_close(got, reference, rtol=0, atol=0)
        torch.testing.assert_close(torch.cat([part[i] for part in chunked], dim=1),
                                   reference, rtol=0, atol=0)
    assert torch.get_float32_matmul_precision() == "high"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA TF32")
@torch.inference_mode()
def test_dsa_latent_index_matches_expanded_key_order_with_tf32():
    torch.set_float32_matmul_precision("high")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(191)
        model = _model("cuda", 4, dsa_top_k=4, ngram_buckets=37)
        tokens = torch.randint(64, (2, 6), device="cuda")
        whole = model(tokens)[:, -1:]
        for chunk_sizes in ((5, 1), (2, 3, 1)):
            cache = _cache(model, latent=True)
            for chunk in tokens.split(chunk_sizes, 1):
                actual = model(chunk, kv_cache=cache)
            assert cache.get_pos() == 6
            torch.testing.assert_close(actual, whole, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("temperature", [0.0, 0.9])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_engine_full_prefix_matches_reference_sampling(device, temperature):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = _model(device, 4, dsa_top_k=4)
    engine = Engine(model, ByteTokenizer())
    prompt = [11, 20, 38, 40, 62]
    expected = list(model.generate(prompt, 6, temperature=temperature, top_k=13, seed=42))
    steps = list(engine.generate_steps(prompt, max_tokens=6, temperature=temperature, top_k=13,
                                      seed=42, full_prefix=True, stop_on_terminal=False, enable_tools=False))
    assert [step.token_ids[0] for step in steps] == expected
    assert steps[-1].finish_reason == ["length"]
    with pytest.raises(ValueError, match="full_prefix"):
        list(engine.generate_steps(prompt, max_tokens=1, full_prefix=True, prefill_chunk_size=2))


@pytest.mark.parametrize("raise_during_test", [False, True])
def test_precision_fixture_restores_after_test_body(raise_during_test):
    from conftest import restore_torch_precision_policy

    def policy():
        return (torch.get_float32_matmul_precision(), torch.get_deterministic_debug_mode(),
                torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic,
                torch.backends.cudnn.benchmark)

    original = policy()
    scope = restore_torch_precision_policy.__wrapped__()
    next(scope)
    torch.set_float32_matmul_precision("high" if original[0] == "highest" else "highest")
    torch.set_deterministic_debug_mode(1 if original[1] != 1 else 0)
    torch.backends.cudnn.allow_tf32 = not original[2]
    torch.backends.cudnn.deterministic = not original[3]
    torch.backends.cudnn.benchmark = not original[4]
    if raise_during_test:
        with pytest.raises(RuntimeError, match="injected"):
            scope.throw(RuntimeError("injected"))
    else:
        scope.close()
    assert policy() == original
