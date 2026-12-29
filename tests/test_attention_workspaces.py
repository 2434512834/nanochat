"""Regression coverage for sparse attention layouts and complete query execution."""

from types import SimpleNamespace

import pytest
import torch

from nanochat.attention.hybrids import SparseMQA
from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles.graph import graph_blocker


@pytest.mark.parametrize("threshold", [0.0, 0.98])
def test_indexcache_refresh_preserves_full_query_axis(monkeypatch, threshold):
    model = GPT(GPTConfig(n_layer=2, n_embd=64, n_head=8, n_kv_head=8, sequence_len=129,
                          vocab_size=128, attention_variant="gated-dsa+indexcache",
                          sparse_budget=128, index_refresh_threshold=threshold))
    model.init_weights()
    calls = [[], []]
    for layer, block in enumerate(model.transformer.h):
        attn = block.attn
        attn.full_sequence_backend = "torch"

        def gather(q, k, v, ids, scores, *, original=attn._gather, calls=calls[layer]):
            calls.append(q.size(1))
            return original(q, k, v, ids, scores)

        monkeypatch.setattr(attn, "_gather", gather)
    ids = torch.randint(128, (1, 129))
    loss = model(ids, ids, document_ids=torch.arange(129)[None] // 43)
    assert calls == [[129], [129]]
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    model.configure_attention_backend("cpu", "sdpa")
    args = SimpleNamespace(cuda_graph="auto", fp8=False, continual_config=None, independent_documents=False)
    assert "dynamic IndexCache refresh" in graph_blocker(model, args, torch.device("cuda"), False)


@pytest.mark.parametrize("length,backend", [(257, "compact"), (521, "compact"), (521, "legacy")])
def test_packed_qsa_selects_all_queries_and_keeps_document_groups(monkeypatch, length, backend):
    model = GPT(GPTConfig(n_layer=4, n_embd=64, n_head=8, n_kv_head=2, sequence_len=length,
                          vocab_size=128, qsa_budget=128, qsa_attention_backend=backend))
    model.init_weights()
    layer = model.transformer.h[3].attn
    positions = torch.arange(length)
    # Row 0 alternates complete/partial groups. Row 1 has no complete groups.
    segments = torch.stack((positions // 9, positions))
    expected = [p for p in range(length - 3) if p % 9 in (0, 4)]
    inspected = []
    original = layer._select_compact

    def check(iq, keys, first, starts, tail, *rest):
        assert iq.size(1) == length
        if backend == "compact":
            assert keys.size(1) == first.size(1) == length // 4
            assert first[0, first[0] < length].tolist() == expected
            assert (first[1] == length).all()
        else:
            assert keys.size(1) == first.size(1) == length
        inspected.append(True)
        return original(iq, keys, first, starts, tail, *rest)

    monkeypatch.setattr(layer, "_select_compact", check)
    x = torch.randn(2, length, 64, requires_grad=True)
    with torch.no_grad():
        layer.c_proj.weight.normal_(std=0.02)
    y = layer(x, (model.cos[:, :length], model.sin[:, :length]), (-1, 0), None,
              document_mask=(positions, segments, -1))
    y.square().mean().backward()
    assert inspected == [True]
    assert x.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in layer.parameters())


@torch.no_grad()
def test_sparse_mqa_gather_workspace_uses_one_physical_kv_head(monkeypatch):
    cfg = GPTConfig(n_layer=4, n_embd=512, n_head=8, n_kv_head=8, sequence_len=129,
                    vocab_size=128, attention_variant="gdp+sparse-mqa", sparse_budget=128)
    model = GPT(cfg)
    model.init_weights()
    layer = model.transformer.h[3].attn
    assert isinstance(layer, SparseMQA)
    observed = []

    def gather(q, k, v, ids, scores):
        assert k.size(2) == v.size(2) == 1
        observed.append(q.size(1))
        return torch.zeros_like(q)

    monkeypatch.setattr(layer, "_gather", gather)
    layer(torch.randn(4, 129, 512), (model.cos[:, :129], model.sin[:, :129]), (-1, 0), None)
    assert observed == [129]


@pytest.mark.parametrize("length,packed,expected_slots", [
    (488, False, 129), (511, False, 134), (512, False, 135), (512, True, 135),
])
def test_csa2_tiled_attention_keeps_full_budget(monkeypatch, length, packed, expected_slots):
    if (not torch.cuda.is_available() or torch.version.hip is not None
            or torch.cuda.get_device_capability()[0] < 8):
        pytest.skip("requires CUDA SM80+")
    model = GPT(GPTConfig(n_layer=3, n_embd=512, n_head=8, n_kv_head=8, sequence_len=length,
                          vocab_size=128, compute_dtype="bfloat16",
                          attention_variant="csa2", sparse_budget=128)).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    calls = []
    for block in model.transformer.h:
        layer = block.attn
        layer.full_sequence_backend = "torch"
        with torch.no_grad():
            layer.c_proj.weight.normal_(std=0.01)

        def record(q, shared, ids, bias, *, run=layer._tiled_indexed):
            calls.append(ids.size(-1))
            return run(q, shared, ids, bias)

        monkeypatch.setattr(layer, "_tiled_indexed", record)
    ids = torch.randint(128, (1, length), device="cuda")
    docs = torch.arange(length, device="cuda")[None] // 81 if packed else None

    def run():
        model.zero_grad(set_to_none=True)
        out = model(ids, document_ids=docs).float()
        out.square().mean().backward()
        grads = [p.grad.detach().float().clone() for p in model.parameters()]
        return [out.detach(), *grads]

    optimized = run()
    assert calls == [expected_slots] * 3
    for block in model.transformer.h:
        monkeypatch.setattr(block.attn, "_can_tile_indexed", lambda _: False)
    reference = run()
    # The tensor-core probability products round to BF16. Compare each
    # tensor's norm against the gathered SDPA implementation.
    for actual, expected in zip(optimized, reference, strict=True):
        assert actual.isfinite().all()
        assert (actual - expected).norm() <= 0.025 * expected.norm() + 1e-6


@pytest.mark.parametrize("options", [
    dict(qsa_budget=16),
    dict(attention_variant="kda+gated-mla"),
    dict(attention_variant="gdp"),
])
def test_packed_fla_builds_one_offset_tensor_per_forward(monkeypatch, options):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16 CUDA")
    pytest.importorskip("fla")
    import nanochat.gpt as gpt
    from nanochat.attention.gdn import GatedDeltaNet

    model = GPT(GPTConfig(n_layer=4, n_embd=64, n_head=2, n_kv_head=2, sequence_len=65,
                          vocab_size=128, compute_dtype="bfloat16", **options)).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    recurrences = [b.attn for b in model.transformer.h if isinstance(b.attn, GatedDeltaNet)]
    assert len(recurrences) >= 3
    for layer in recurrences:
        layer.full_sequence_backend = "fla"
    offsets = []
    packed_offsets = gpt.packed_offsets

    def record(starts):
        result = packed_offsets(starts)
        offsets.append(result)
        return result

    monkeypatch.setattr(gpt, "packed_offsets", record)
    tokens = torch.randint(128, (2, 65), device="cuda")
    positions = torch.arange(65, device="cuda")
    docs = (positions[None] // torch.tensor([[18], [31]], device="cuda")) % 2
    model(tokens, tokens, document_ids=docs).backward()
    assert [o.tolist() for o in offsets] == [[0, 18, 36, 54, 65, 96, 127, 130]]
    assert all(layer.last_gdn_backend == "fla" for layer in recurrences)
