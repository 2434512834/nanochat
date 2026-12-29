"""Exercise native stage SUM and optimizer ownership with two CPU ranks."""

from copy import deepcopy
from datetime import timedelta
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn

from nanochat.optim import MuonAdamW
from nanochat.training_routes.actor_critic import ActorCritic
from nanochat.training_routes.continual import Continual
from nanochat.training_routes.parallel import StageGroup
from nanochat.training_routes.stage_optimizer import (
    STAGE_OPTIMIZER_LAYOUT, make_optimizer, optimizer_shard_metadata, prepare_stage_update,
    validate_stage_optimizer_layout,
)


class _Actor(nn.Module):
    config = SimpleNamespace(n_embd=6)

    def __init__(self):
        super().__init__()
        self.rows = nn.Parameter(torch.full((4, 256), .25, dtype=torch.bfloat16))
        self.flat = nn.Parameter(torch.full((3, 512), .25, dtype=torch.bfloat16))
        self.indivisible = nn.Parameter(torch.full((3, 513), .25))
        self.matrices = nn.ParameterList([nn.Parameter(torch.eye(4)) for _ in range(3)])

    def setup_optimizer(self, *, matrix_lr, adamw_weight_decay, **_):
        return MuonAdamW([
            dict(kind="adamw", params=[self.rows, self.flat, self.indivisible],
                 lr=matrix_lr, betas=(.9, .95), eps=1e-8, weight_decay=adamw_weight_decay,
                 state_dtype="float32"),
            dict(kind="muon", params=list(self.matrices), lr=matrix_lr, momentum=.9,
                 beta2=.95, ns_steps=5, weight_decay=0., use_bf16=False),
        ])


def _bytes(optimizer):
    return sum(t.numel() * t.element_size() for row in optimizer.state.values()
               for t in row.values() if torch.is_tensor(t))


def _backward(model, optimizer, scale):
    optimizer.zero_grad(set_to_none=True)
    loss = sum(param.float().sum() * ((index + 1) * scale)
               for index, param in enumerate(model.parameters()))
    loss.backward()


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    args = SimpleNamespace(lr=.01)
    reference = ActorCritic(_Actor(), cpu)
    replicated = make_optimizer(reference, args)
    replicated.set_gradient_policy(1.)
    world_size = 2
    # The two ranks contribute unequal supervision and different numerators.
    counts = (1, 3)
    scales = (counts[0] / 32, counts[1] / 16)
    _backward(reference, replicated, sum(scales) / sum(counts))
    expected_norm = math.sqrt(sum(p.grad.double().square().sum().item() for p in reference.parameters()))
    replicated.step()

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=35))
    try:
        model = ActorCritic(_Actor(), cpu)
        optimizer = make_optimizer(model, args)
        group = StageGroup.__new__(StageGroup)
        group.rank, group.size, group.device = rank, world_size, cpu

        def update(net, opt, multiplier=1.):
            total = group.total(counts[rank])
            _backward(net, opt, multiplier * scales[rank] / total)
            norms = []
            opt.step(**prepare_stage_update(net, group, norms.append))
            assert norms == [opt.last_step_stats["global_grad_norm"]]

        with patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as scatter, \
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce, \
                patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather:
            update(model, optimizer)
        # One ReduceScatter and one AllGather per sharded parameter/group.
        # AllReduce covers the denominator, preflight vote, two replicas and norm.
        assert (scatter.call_count, reduce.call_count, gather.call_count) == (4, 5, 4)
        assert optimizer.last_step_stats["global_grad_norm"] == pytest.approx(expected_norm, rel=1e-6)
        assert optimizer.last_step_stats["clipped"]
        torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=1e-6, atol=1e-7)
        assert not torch.equal(model.critic.weight, torch.zeros_like(model.critic.weight))

        for param, shape in ((model.actor.rows, (2, 256)), (model.actor.flat, (768,)),
                             (model.actor.indivisible, (3, 513)), (model.critic.weight, (3,)),
                             (model.critic.bias, (1,))):
            row = optimizer.state[param]
            assert row["exp_avg"].shape == row["exp_avg_sq"].shape == shape
            assert row["exp_avg"].dtype == row["exp_avg_sq"].dtype == torch.float32
            assert row["step"] == 1
            if param.dtype == torch.bfloat16:
                assert row["master_weight"].shape == shape
                assert row["master_weight"].dtype == torch.float32
        muon = optimizer.state[model.actor.matrices[0]]
        assert muon["momentum_buffer"].shape == (2, 4, 4)
        assert muon["second_momentum_buffer"].shape == (2, 4, 1)
        if rank == 1:
            assert muon["momentum_buffer"][1].count_nonzero() == 0
            assert muon["second_momentum_buffer"][1].count_nonzero() == 0
        assert _bytes(optimizer) < _bytes(replicated)
        print(json.dumps(dict(rank=rank, sharded_state_bytes=_bytes(optimizer),
                              replicated_state_bytes=_bytes(replicated),
                              gradient_norm=optimizer.last_step_stats["global_grad_norm"])), flush=True)

        restored = ActorCritic(_Actor(), cpu)
        restored.load_state_dict(model.state_dict())
        restored_optimizer = make_optimizer(restored, args)
        shard = optimizer_shard_metadata(model, optimizer, group)
        assert shard == optimizer_shard_metadata(restored, restored_optimizer, group)
        assert shard["param_groups"][-1]["parameters"][0][0] == "critic.weight"
        restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()), require_initialized=True)
        update(model, optimizer, 2.)
        update(restored, restored_optimizer, 2.)
        torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
        restored_state, continuous_state = restored_optimizer.state_dict(), optimizer.state_dict()
        assert restored_state["param_groups"] == continuous_state["param_groups"]
        assert restored_state["state"].keys() == continuous_state["state"].keys()
        for index, row in continuous_state["state"].items():
            restored_row = restored_state["state"][index]
            assert restored_row.keys() == row.keys()
            for key, value in row.items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(restored_row[key], value, rtol=0, atol=0)
                else:
                    assert restored_row[key] == value
    finally:
        dist.destroy_process_group()


def test_sharded_stage_matches_unsharded_global_update_and_restores(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def test_stage_optimizer_resume_requires_marked_matching_topology():
    validate_stage_optimizer_layout({}, 1)
    valid = dict(world_size=2, optimizer_state_layout=STAGE_OPTIMIZER_LAYOUT)
    validate_stage_optimizer_layout(valid, 2)
    with pytest.raises(ValueError, match="sharding layout"):
        validate_stage_optimizer_layout(dict(world_size=2), 2)
    for saved, size in ((valid, 1), (valid, 3), ({}, 2)):
        with pytest.raises(ValueError, match="world size"):
            validate_stage_optimizer_layout(saved, size)


def test_continual_rejection_restores_critic_optimizer_and_gradients():
    model = ActorCritic(_Actor(), torch.device("cpu"))
    optimizer = make_optimizer(model, SimpleNamespace(lr=.01))
    continual = Continual.__new__(Continual)
    continual.model, continual.retries, continual.decay = model.actor, 0, .5
    continual.evaluate = lambda: {}
    continual.compare = lambda metrics: (["retention"], {})
    _backward(model, optimizer, .01)
    initial_weights = deepcopy(model.state_dict())
    initial_grads = [p.grad.clone() for p in model.parameters()]

    with pytest.raises(RuntimeError, match="Restored last accepted weights and optimizer"):
        continual.step(optimizer, trainable=model)

    torch.testing.assert_close(model.state_dict(), initial_weights, rtol=0, atol=0)
    torch.testing.assert_close([p.grad for p in model.parameters()], initial_grads, rtol=0, atol=0)
    assert not optimizer.state
