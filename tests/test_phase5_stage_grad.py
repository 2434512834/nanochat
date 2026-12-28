"""Stage training sums globally weighted gradients, preserving each local view."""
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from nanochat.training_routes.parallel import StageGroup
from nanochat.optim import MuonAdamW


def _stage_worker(rank, rendezvous, layout):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank,
                            timeout=timedelta(seconds=30))
    try:
        group = StageGroup.__new__(StageGroup)
        group.rank, group.size, group.device = rank, 2, torch.device("cpu")
        model = torch.nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        reference = torch.nn.Parameter(torch.zeros_like(model.weight))
        first = torch.tensor([[-4., -3., -2., -1.], [1., 2., 3., 4.]])
        second = torch.tensor([[1., 5., -2., 4.], [-3., -1., 2., -5.]])
        reference.grad = first + second
        backing = torch.full((2, 8), -17.)
        if rank == 1:
            grad = second.clone()
        elif layout == "transpose":
            grad = first.t().contiguous().t()
        else:
            grad = backing[:, 1::2]
            grad.copy_(first)
        model.weight.grad = grad
        original = (grad.data_ptr(), grad.stride(), grad.storage_offset())
        group.sync_gradients(model)
        assert model.weight.grad is grad
        assert (grad.data_ptr(), grad.stride(), grad.storage_offset()) == original
        assert (backing[:, ::2] == -17).all()
        assert torch.equal(grad, reference.grad)

        # Compare the actual post-reduction clip and stage Muon update.
        def make(params):
            return MuonAdamW([dict(kind="muon", params=list(params), lr=.01,
                                   momentum=.95, beta2=.9, ns_steps=5,
                                   weight_decay=0., use_bf16=False)], distributed=False)

        actual = make(model.parameters())
        expected = make([reference])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        ref_norm = torch.nn.utils.clip_grad_norm_([reference], 1., error_if_nonfinite=True)
        assert torch.equal(norm, ref_norm)
        actual.step()
        expected.step()
        assert torch.equal(model.weight, reference)
        torch.testing.assert_close(actual.state[model.weight], expected.state[reference], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("layout", ["transpose", "strided"])
def test_stage_gradient_sum_preserves_views(tmp_path, layout):
    torch.multiprocessing.spawn(_stage_worker, args=((tmp_path / "store").as_uri(), layout),
                                nprocs=2)
