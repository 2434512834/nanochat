"""Verify the single-rank CUDA Muon update against an independent FP64 SVD oracle."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import nanochat.optim as optim
from test_optimizer_numeric_audit import _fp64_muon, _relative


CASES = [(15, 64, 64, 0), (5, 64, 256, 0), (7, 256, 64, 64)]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def compare(monkeypatch, count, rows, cols, block):
    rng = torch.Generator().manual_seed(139)
    initial = torch.randn(count, rows, cols, generator=rng) * .02
    weights = initial.double()
    momentum = torch.zeros_like(weights)
    variance = torch.zeros_like(weights[..., :1] if rows >= cols else weights[:, :1])
    params = [torch.nn.Parameter(x.cuda()) for x in initial]
    optimizer = optim.MuonAdamW([dict(
        kind="muon", params=params, momentum=.95, beta2=.9, ns_steps=5,
        lr=.02 / max(1., rows / cols)**.5, weight_decay=.1, block_rows=block, use_bf16=False,
    )])
    optimizer.set_gradient_policy(.1)

    projections = []
    scale = optim._scale_fp32

    def capture(work, *args):
        projections.append(work.detach().cpu())
        return scale(work, *args)

    monkeypatch.setattr(optim, "_scale_fp32", capture)
    last = initial
    for step in range(4):
        grad = torch.randn(count, cols, rows, generator=rng).mT * .001
        norm = grad.double().norm().item()
        clipped = grad.double() * min(1., .1 / norm)
        weights, momentum, variance, polar = _fp64_muon(weights, clipped, momentum, variance, 5, block)
        for param, g in zip(params, grad, strict=True):
            param.grad = g.cuda()
        optimizer.step()

        assert optimizer.last_step_stats["global_grad_norm"] == pytest.approx(norm, rel=2e-6)
        assert optimizer.last_step_stats["clip_coefficient"] == pytest.approx(.1 / norm, rel=2e-6)
        assert torch.equal(torch.stack([param.grad for param in params]).cpu(), grad)
        raw = projections.pop()
        assert torch.isfinite(raw).all() and _relative(raw, polar) <= 3e-5

        state = optimizer.state[params[0]]
        actual_weights = torch.stack(params).detach().cpu()
        for actual, expected, bound in (
            (actual_weights, weights, 1e-5),
            (state["momentum_buffer"].cpu(), momentum, 2e-6),
            (state["second_momentum_buffer"].cpu(), variance, 3e-5),
        ):
            error = _relative(actual, expected)
            assert error <= bound, (step, error)
        delta = actual_weights.double() - last.double()
        assert torch.isfinite(delta).all() and delta.norm() > 0
        last = actual_weights


@pytest.mark.parametrize("count,rows,cols,block", CASES)
def test_muon_cuda_vs_svd(monkeypatch, count, rows, cols, block):
    compare(monkeypatch, count, rows, cols, block)


def test_muon_after_reduction_cache_pressure():
    """Prior projection shapes must preserve the arithmetic of the next group."""
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        (str(root), str(root / "tests"), os.environ.get("PYTHONPATH", ""))))
    probe = """
from test_muon_cuda_oracle import CASES, compare, optim, pytest, torch

with torch._dynamo.config.patch(recompile_limit=2), torch.no_grad():
    for count in (2, 3):
        work = torch.ones(count, 64, 64, device="cuda")
        optim._prepare_fp32(work, torch.zeros_like(work), torch.tensor(.95), 0, False)
        optim._scale_fp32(work, torch.zeros_like(work[..., :1]), torch.tensor(.9), -1)
    with pytest.MonkeyPatch.context() as patch:
        compare(patch, *CASES[-1])
    assert torch._dynamo.config.recompile_limit == 2
"""
    result = subprocess.run([sys.executable, "-c", probe], cwd=root, env=env,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
