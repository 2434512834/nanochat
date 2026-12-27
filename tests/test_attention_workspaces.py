"""Regression coverage for the workspace bounds used by sparse attention."""

from types import SimpleNamespace

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles.graph import graph_blocker


@pytest.mark.parametrize("threshold", [0.0, 0.98])
def test_indexcache_refresh_keeps_shared_gathers_bounded(monkeypatch, threshold):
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
    assert calls == [[64, 64, 1], [64, 64, 1]]
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    model.configure_attention_backend("cpu", "sdpa")
    args = SimpleNamespace(cuda_graph="auto", fp8=False, continual_config=None, independent_documents=False)
    assert "dynamic IndexCache refresh" in graph_blocker(model, args, torch.device("cuda"), False)


@pytest.mark.parametrize("length", [257, 521])
def test_packed_qsa_indexes_only_complete_groups(monkeypatch, length):
    model = GPT(GPTConfig(n_layer=4, n_embd=64, n_head=8, n_kv_head=2, sequence_len=length,
                          vocab_size=128, qsa_budget=128))
    model.init_weights()
    layer = model.transformer.h[3].attn
    positions = torch.arange(length)
    # Row 0 alternates complete/partial groups. Row 1 has no complete groups.
    segments = torch.stack((positions // 9, positions))
    expected = [p for p in range(length - 3) if p % 9 in (0, 4)]
    inspected = []
    original = layer._compact_parts

    def check(iq, keys, first, starts, tail, *rest):
        assert keys.size(1) == first.size(1) == length // 4
        assert first[0, first[0] < length].tolist() == expected
        assert (first[1] == length).all()
        inspected.append(True)
        return original(iq, keys, first, starts, tail, *rest)

    monkeypatch.setattr(layer, "_compact_parts", check)
    x = torch.randn(2, length, 64, requires_grad=True)
    with torch.no_grad():
        layer.c_proj.weight.normal_(std=0.02)
    y = layer(x, (model.cos[:, :length], model.sin[:, :length]), (-1, 0), None,
              document_mask=(positions, segments, -1))
    y.square().mean().backward()
    assert inspected
    assert x.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in layer.parameters())
