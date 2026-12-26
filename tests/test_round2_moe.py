"""Separate strict MoE prefix equality from the fixed expert-size control."""
import pytest
import torch

import nanochat.training_routes.experts as experts
from scripts.branch_validation import probe


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA MoE dispatch"))])
def device(request):
    threads = torch.get_num_threads()
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng():
            yield request.param
    finally:
        torch.set_deterministic_debug_mode(mode)
        torch.set_num_threads(threads)


@pytest.mark.parametrize("fixed_rows", [False, True], ids=["production", "fixed_rows"])
def test_suffix_change_preserves_prefix(device, fixed_rows, monkeypatch):
    select = experts.SparseExperts.select
    dispatch = experts.local_dispatch
    routes = []

    def record(self, logits):
        scores, indices = select(self, logits)
        # Only the two full evaluations, excluding training and KV chunks.
        if not self.training and len(indices) == 2 * 33:
            routes.append(indices.reshape(2, 33, -1)[:, :17].clone())
        return scores, indices

    def padded(modules, x, sizes, **kwargs):
        if torch.is_grad_enabled():
            return dispatch(modules, x, sizes, **kwargs)
        return torch.cat([
            module(torch.nn.functional.pad(rows, (0, 0, 0, len(x) - len(rows))))[:len(rows)]
            for module, rows in zip(modules, x.split(sizes), strict=True)
        ])

    monkeypatch.setattr(experts.SparseExperts, "select", record)
    if fixed_rows:
        monkeypatch.setattr(experts, "local_dispatch", padded)
    result = probe("moe", device, seed=42)
    assert result["replay"]
    assert len(routes) == 12
    for layer, (before, after) in enumerate(zip(routes[:6], routes[6:], strict=True)):
        assert torch.equal(before, after), layer
    assert result["causal"], "Changing only the suffix changed prefix logits bitwise"


@torch.no_grad()
def test_deterministic_dispatch_across_tile_boundaries(device):
    modules = torch.nn.ModuleList([torch.nn.Linear(128, 128, bias=False) for _ in range(4)]).eval().to(device)
    tokens = torch.randn(2048, 128, device=device)
    # Move suffix rows from expert 1 to expert 0, crossing the first tile
    # boundary. The other experts include an empty batch and a multi-tile batch.
    before = experts.local_dispatch(modules, tokens, [540, 500, 0, 1008])
    after = experts.local_dispatch(modules, tokens, [700, 340, 0, 1008], skip_empty=True)
    assert before.shape == after.shape == tokens.shape
    assert torch.equal(before[:540], after[:540])
    assert torch.equal(before[1040:], after[1040:])
