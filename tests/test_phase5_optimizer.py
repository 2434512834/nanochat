"""Regression cases for low-precision coefficients and native AdamW collectives."""
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanochat.optim import MuonAdamW


def _adam(*params):
    return MuonAdamW([{
        "kind": "adamw", "params": list(params), "lr": .01, "betas": (.8, .95),
        "eps": 1e-8, "weight_decay": .01, "state_dtype": "float32",
    }])


def test_step_closure_evaluates_once_with_grad_and_returns_loss():
    p = torch.nn.Parameter(torch.tensor([2.]))
    opt = _adam(p)
    losses = []

    def closure():
        opt.zero_grad()
        loss = p.square().sum()
        loss.backward()
        losses.append(loss)
        return loss

    with torch.no_grad():
        result = opt.step(closure=closure)
    assert len(losses) == 1 and result is losses[0] and result.item() == 4
    assert p.grad is not None
    assert p.grad.item() == 4 and p.item() < 2
    assert opt.state[p]["step"] == 1
    assert opt.last_step_stats["global_grad_norm"] == 4

    def failure():
        raise RuntimeError("closure failed")

    before = p.detach().clone()
    with pytest.raises(RuntimeError, match="closure failed"):
        opt.step(failure)
    assert opt.last_step_stats is None and opt.state[p]["step"] == 1
    assert torch.equal(p, before)


@pytest.mark.parametrize("momentum,beta2", [(.999, .9), (.9, .999)])
def test_bf16_muon_retains_small_gradient_contributions(momentum, beta2):
    p = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))
    p.grad = torch.eye(2, dtype=p.dtype)
    opt = MuonAdamW([{
        "kind": "muon", "params": [p], "momentum": momentum, "beta2": beta2, "lr": .01,
        "ns_steps": 5, "weight_decay": 0., "use_bf16": False,
    }])
    opt.step()
    # The normalized polar update of I is I. Each row has mean square 1/2.
    state = opt.state[p]
    expected = (p.grad.float() * (1 - torch.tensor(momentum))).to(p.dtype)
    assert torch.equal(state["momentum_buffer"][0], expected)
    assert state["second_momentum_buffer"].float().mean().item() == pytest.approx(
        .5 * (1 - beta2), rel=.01)
    torch.testing.assert_close(p.float(), -.01 * torch.eye(2), atol=0., rtol=.01)


@pytest.mark.parametrize("field", ["momentum", "beta2"])
def test_muon_rejects_implicit_fp32_freeze_before_update_or_restore(field):
    p = torch.nn.Parameter(torch.zeros(2, 2))
    p.grad = torch.eye(2)
    opt = MuonAdamW([{
        "kind": "muon", "params": [p], "momentum": .95, "beta2": .9, "lr": .01,
        "ns_steps": 5, "weight_decay": 0., "use_bf16": False,
    }])
    saved = opt.state_dict()
    saved["param_groups"][0][field] = 1 - 1e-9
    with pytest.raises(ValueError, match=field):
        opt.load_state_dict(saved)
    opt.param_groups[0][field] = 1 - 1e-9
    with pytest.raises(ValueError, match=field):
        opt.step()
    assert not opt.state and not p.count_nonzero() and opt.last_step_stats is None


def _adamw_worker(rank, path, fp16):
    # Both replicated and sharded AdamW paths must use logical gradient order.
    params, refs = [], []
    for size in (4, 32):
        dtype = torch.float16 if fp16 else torch.float32
        p = torch.nn.Parameter(torch.zeros(size, size, dtype=dtype))
        ref = torch.nn.Parameter(torch.zeros_like(p))
        if fp16:
            # A representable average with an out-of-range intermediate sum.
            p.grad = torch.full_like(p, 40000.)
            ref.grad = p.grad.clone()
        else:
            values = torch.arange(size * size).view(size, size) / 8 - size
            p.grad = values.t().contiguous().t() if rank == 0 else values + 1
            ref.grad = values + .5
        params.append(p)
        refs.append(ref)
    reference = _adam(*refs)
    reference.step()
    dist.init_process_group("gloo", init_method=Path(path).as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        opt = _adam(*params)
        opt.step()
        for p, ref in zip(params, refs, strict=True):
            assert torch.equal(p, ref)
            for name in ("exp_avg", "exp_avg_sq"):
                expected = reference.state[ref][name]
                if p.numel() >= 1024:
                    expected = expected.chunk(2)[rank]
                assert torch.equal(opt.state[p][name], expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fp16", [False, True], ids=["different-strides", "finite-fp16-average"])
def test_native_adamw_gloo_matches_logical_mean(tmp_path, fp16):
    mp.spawn(_adamw_worker, args=(str(tmp_path / "store"), fp16), nprocs=2)
