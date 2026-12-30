from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from nanochat.optim import MuonAdamW
from nanochat.reasoning.protocol import REGION_IDS
from nanochat.supervised_loss import coefficients_for_window, count_target_regions, resolve_region_weights


def _batches(rank, empty_peer):
    ignore, reasoning, answer = (REGION_IDS[key] for key in ("ignore", "reasoning", "answer"))
    if rank == 0:
        return [(torch.tensor([[1.0, 2.0]]), torch.tensor([0]), torch.tensor([answer])),
                (torch.tensor([[0.0, 1.0], [2.0, 1.0]]), torch.tensor([1, 2]),
                 torch.tensor([reasoning, reasoning]))]
    answer_region = ignore if empty_peer else answer
    return [(torch.tensor([[2.0, 1.0], [1.0, 3.0]]), torch.tensor([-1, -1 if empty_peer else 2]),
             torch.tensor([ignore, answer_region]))]


def _worker(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        weights = resolve_region_weights("token_weighted", overrides=["answer=3"])
        for empty_peer in (False, True):
            matrix = torch.nn.Parameter(torch.tensor([[0.1, 0.3], [0.4, -0.2], [-0.1, -0.3]]))
            local = _batches(rank, empty_peer)
            counts = sum(count_target_regions(regions) for _, _, regions in local)
            dist.all_reduce(counts)
            coefficients = torch.tensor(coefficients_for_window(counts.tolist(), weights, 2))
            for x, target, regions in local:
                losses = F.cross_entropy(x @ matrix.T, target, reduction="none", ignore_index=-1)
                (losses * coefficients[regions]).sum().backward()
            assert matrix.grad is not None
            if rank == 1 and empty_peer:
                assert not matrix.grad.any()

            reference = matrix.detach().requires_grad_()
            examples = _batches(0, empty_peer) + _batches(1, empty_peer)
            x, target, regions = (torch.cat([batch[index] for batch in examples]) for index in range(3))
            mass = torch.tensor(weights)[regions]
            losses = F.cross_entropy(x @ reference.T, target, reduction="none", ignore_index=-1)
            (losses * mass).sum().div(mass.sum()).backward()

            optimizer = MuonAdamW([dict(kind="adamw", params=[matrix], lr=0.01,
                                        betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)])
            captured = []

            def capture(group, info, gather_list, rank, world_size):
                captured.append(info["param_infos"][matrix]["grad_slice"].clone())

            optimizer._compute_adamw = capture
            optimizer.step()
            torch.testing.assert_close(captured[0], reference.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires the Gloo backend")
def test_weighted_objective_accumulation_with_unequal_ranks_and_empty_peer(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)
