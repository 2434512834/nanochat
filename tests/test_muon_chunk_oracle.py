"""Independent SVD oracle for actual FP32 CUDA optimizer steps, including tails."""
import json

import pytest
import torch

import nanochat.optim as optim
from test_optimizer_numeric_audit import _fp64_muon, _relative


CASES = [(15, 64, 64, 2, 0), (5, 64, 256, 4, 0), (7, 256, 64, 3, 64)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows,bf16", [(4, False), (128, True)])
def test_d32_index_projections_match_full_group(rows, bf16):
    from scripts.muon_stage_audit import new_opt

    rng = torch.Generator(device="cuda").manual_seed(139)
    values = torch.randn(32, rows, 2048, generator=rng, device="cuda") * .02
    gradients = torch.randn(32, 2048, rows, generator=rng, device="cuda").mT.mul_(1e-5)
    for chunk in (0, 2, 4, 8, 16):
        params, opt = new_opt(values, gradients, chunk, bf16, 5)
        opt.step()
        state = opt.state[params[0]]
        result = (torch.stack(params).detach(), state["momentum_buffer"], state["second_momentum_buffer"])
        if not chunk:
            reference = result
        for actual, expected in zip(result, reference, strict=True):
            assert torch.isfinite(actual).all()
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("limit", [2, 4, 5, 8])
def test_compiled_operands_do_not_guard_on_stack(monkeypatch, limit):
    """Exercise the actual slices and singleton padding without compiling on CPU."""
    work = torch.randn(5, 16, 32)
    values = [torch.randn(16, 32) for _ in work]
    seen = []

    def polar(operand, steps):
        assert operand._base is None
        seen.append(len(operand))
        return optim._polar_iterations(operand, steps, fused=True)

    def apply(operand, *args):
        assert operand._base is None
        assert operand.untyped_storage().data_ptr() == work.untyped_storage().data_ptr()
        optim._apply_muon(operand, *args)

    for name in ("_prepare_fp32", "_scale_fp32"):
        fn = getattr(optim, name)
        monkeypatch.setattr(optim, name, getattr(fn, "__wrapped__", fn))
    monkeypatch.setattr(optim, "_polar_batched", polar)
    monkeypatch.setattr(optim, "_apply_fp32", apply)
    optim._staged_fp32_update(
        work, values, torch.zeros_like(work), torch.zeros(5, 1, 32),
        *map(torch.tensor, (.95, .02, .1, .9)), 5, -2, 0, limit, False,
    )
    assert seen == {2: [2, 2, 2], 4: [4, 2], 5: [5], 8: [5]}[limit]
    assert torch.isfinite(work).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("shape,dim", [((5, 64, 256), -2), ((7, 256, 64), -1)])
def test_private_stack_scaling_is_bitwise_equal(device, shape, dim):
    scale = getattr(optim._scale_fp32, "__wrapped__", optim._scale_fp32)
    rng = torch.Generator().manual_seed(127)
    original = torch.randn(shape, generator=rng).to(device)
    original[0].zero_()
    prepare = getattr(optim._prepare_fp32, "__wrapped__", optim._prepare_fp32)
    for block in (0, 32):
        ref, work = original.clone(), original.clone()
        m1, m2 = torch.zeros_like(original), torch.zeros_like(original)
        prepare(ref, m1, torch.tensor(.95), block, True)
        prepare(work, m2, torch.tensor(.95), block, True, True)
        for a, b in ((ref, work), (m1, m2)):
            assert torch.isfinite(a).all()
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    variance = original.square().mean(dim, keepdim=True)
    left, right = variance.clone(), variance.clone()
    for _ in range(3):
        ref, work = original.clone(), original.clone()
        scale(ref, left, torch.tensor(.9), dim)
        scale(work, right, torch.tensor(.9), dim, True)
        for a, b in ((ref, work), (left, right)):
            assert torch.isfinite(a).all()
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("count,rows,cols,chunk,block", CASES)
def test_muon_cuda_vs_svd(monkeypatch, count, rows, cols, chunk, block):
    compare(monkeypatch, count, rows, cols, chunk, block, include_baseline=False)


def compare(monkeypatch, count, rows, cols, chunk, block, *, include_baseline):
    rng = torch.Generator().manual_seed(139)
    initial = torch.randn(count, rows, cols, generator=rng) * .02
    p = initial.double()
    m = torch.zeros_like(p)
    v = torch.zeros_like(p[..., :1] if rows >= cols else p[:, :1])
    if include_baseline:
        legacy = [x.cuda().float() for x in (p, m, v)]
    coefficients = tuple(map(torch.tensor, (.95, .02, .1, .9)))
    arms = {}
    for size in (0, chunk):
        params = [torch.nn.Parameter(x.cuda()) for x in initial]
        opt = optim.MuonAdamW([dict(kind="muon", params=params, momentum=.95, beta2=.9,
            ns_steps=5, lr=.02 / max(1., rows / cols)**.5, weight_decay=.1,
            block_rows=block, use_bf16=False)])
        opt.set_gradient_policy(.1)
        opt.muon_update_chunk = size
        arms[size] = (params, opt)

    projections = []
    scale = optim._scale_fp32

    def capture(work, *args):
        projections.append(work.detach().cpu())
        return scale(work, *args)

    monkeypatch.setattr(optim, "_scale_fp32", capture)
    errors = {}
    last = {}
    max_polar = 0.
    max_gap = 0.
    for step in range(4):
        grad = torch.randn(count, cols, rows, generator=rng).mT * .001
        norm = grad.double().norm().item()
        clipped = grad.double() * min(1., .1 / norm)
        previous = p
        p, m, v, polar = _fp64_muon(p, clipped, m, v, 5, block)
        outputs = {}
        for size, (params, opt) in arms.items():
            for param, g in zip(params, grad, strict=True):
                param.grad = g.cuda()
            opt.step()
            assert opt.last_step_stats["global_grad_norm"] == pytest.approx(norm, rel=2e-6)
            assert opt.last_step_stats["clip_coefficient"] == pytest.approx(.1 / norm, rel=2e-6)
            assert torch.equal(torch.stack([t.grad for t in params]).cpu(), grad)
            state = opt.state[params[0]]
            outputs[size] = (torch.stack(params).detach().cpu(), state["momentum_buffer"].cpu(),
                             state["second_momentum_buffer"].cpu())
            raw = projections.pop()
            max_polar = max(max_polar, _relative(raw, polar))
            assert max_polar <= 3e-5
            assert torch.isfinite(raw).all()
        max_gap = max(max_gap, (outputs[0][0] - outputs[chunk][0]).abs().max().item())
        torch.testing.assert_close(outputs[0], outputs[chunk], rtol=1e-5, atol=1e-6)
        if include_baseline:
            # Keep the original fused implementation as an independent execution path.
            coeff = arms[0][1].last_step_stats["clip_coefficient"]
            optim.muon_step_fused(grad.contiguous().cuda().mul_(coeff), *legacy, *coefficients,
                                  5, -1 if rows >= cols else -2, False, block)
            outputs["legacy"] = tuple(t.cpu() for t in legacy)
        for key, (weights, momentum, variance) in outputs.items():
            stats = errors.setdefault(str(key), dict(param=0., momentum=0., variance=0., update=0.))
            for name, actual, expected, bound in (
                ("param", weights, p, 1e-5), ("momentum", momentum, m, 2e-6),
                ("variance", variance, v, 3e-5),
            ):
                error = _relative(actual, expected)
                assert error <= bound, (step, key, name, error)
                stats[name] = max(stats[name], error)
            delta = weights.double() - last[key] if step else weights.double() - initial.double()
            stats["update"] = max(stats["update"], _relative(delta, p - previous))
            assert torch.isfinite(delta).all() and delta.norm() > 0
        last = {key: result[0].double() for key, result in outputs.items()}
    print(json.dumps(dict(shape=list(p.shape), max_relative_l2=errors,
                          polar_relative_l2=max_polar, max_chunk_gap=max_gap)))


if __name__ == "__main__":
    # Historical diagnostic. Apply the same gates to the frozen fused baseline,
    # even though the live single-GPU FP32 optimizer no longer calls it.
    for case in CASES:
        with pytest.MonkeyPatch.context() as patch:
            compare(patch, *case, include_baseline=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_muon_after_reduction_cache_pressure():
    """Prior projection shapes must not change the arithmetic of the next group."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    # Keep the cold Dynamo cache and the reduced specialization budget private.
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        (str(root), str(root / "tests"), os.environ.get("PYTHONPATH", ""))))
    probe = """
from test_muon_chunk_oracle import CASES, compare, optim, pytest, torch

with torch._dynamo.config.patch(recompile_limit=2), torch.no_grad():
    for count in (2, 3):
        work = torch.ones(count, 64, 64, device="cuda")
        optim._prepare_fp32(work, torch.zeros_like(work), torch.tensor(.95), 0, False, False)
        optim._scale_fp32(work, torch.zeros_like(work[..., :1]), torch.tensor(.9), -1, False)
    with pytest.MonkeyPatch.context() as patch:
        compare(patch, *CASES[-1], include_baseline=False)
    assert torch._dynamo.config.recompile_limit == 2
"""
    result = subprocess.run([sys.executable, "-c", probe], cwd=root, env=env,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
