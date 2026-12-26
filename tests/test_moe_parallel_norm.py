"""Two-rank reference checks for stage expert-parallel gradient clipping."""
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import multiprocessing as mp, nn

from nanochat.training_routes.parallel import clip_expert_gradients


def _run_clip(rank, path):
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    try:
        block = nn.Module()
        block.mlp = nn.Module()
        block.mlp.experts = nn.Linear(2, 1, bias=False)
        block.mlp.router = nn.Linear(2, 1, bias=False)
        model = nn.Sequential(block)
        private = block.mlp.experts.weight
        shared = block.mlp.router.weight

        # The owner gradients are distinct; the replicated router is already reduced.
        for dtype, size in [(torch.float32, 1e20), (torch.bfloat16, 1e20),
                            (torch.float16, 1e3), (torch.float32, 1e-30)]:
            model.to(dtype)
            ref = torch.tensor([[3 * size, 0], [4 * size, 0], [0, 12 * size]], dtype=dtype)
            private.grad = ref[rank:rank + 1].clone()
            shared.grad = ref[2:].clone()
            expected = ref.double().norm()
            norm = clip_expert_gradients(model, 1.)
            assert norm.dtype == torch.float32
            torch.testing.assert_close(norm, expected.float(), atol=0, rtol=1e-6)
            clipped = (ref.double() / (expected + 1e-6).clamp_min(1.)).to(dtype)
            torch.testing.assert_close(private.grad, clipped[rank:rank + 1])
            torch.testing.assert_close(shared.grad, clipped[2:])
            if dtype == torch.float32 and size > 1:
                before = private.detach().clone()
                torch.optim.SGD(model.parameters(), lr=1.).step()
                torch.testing.assert_close(private, before - clipped[rank:rank + 1])

        # One or both local lists may be empty. Both ranks must join the reduction.
        for has_private, has_shared, expected_norm in [(True, False, 5.), (False, True, 12.), (False, False, 0.)]:
            private.grad = torch.tensor([[3., 4.]]) if has_private and rank else None
            shared.grad = torch.tensor([[0., 12.]]) if has_shared else None
            norm = clip_expert_gradients(model, 1.)
            assert norm.item() == expected_norm

        # Reject a subnormal clip coefficient before a flush-to-zero backend
        # can silently erase even the largest gradients.
        private.grad = torch.tensor([[1e38, 0.]])
        before = private.grad.clone()
        with pytest.raises(ValueError, match="unsafe clip coefficient"):
            clip_expert_gradients(model, 1.)
        torch.testing.assert_close(private.grad, before)

        # A bad replica must veto the update on every rank before any gradient changes.
        for bad_param in (private, shared):
            for bad_value in (float("inf"), float("nan")):
                private.grad = torch.ones_like(private)
                shared.grad = torch.ones_like(shared)
                if rank:
                    bad_param.grad[0, 0] = bad_value
                originals = (private.grad.clone(), shared.grad.clone())
                with pytest.raises(ValueError, match="Nonfinite"):
                    clip_expert_gradients(model, 1.)
                torch.testing.assert_close((private.grad, shared.grad), originals, equal_nan=True)
    finally:
        dist.destroy_process_group()


def test_expert_parallel_clip_global_norm(tmp_path):
    mp.start_processes(_run_clip, args=(str(tmp_path / "rendezvous"),), nprocs=2, start_method="spawn")
