"""Independent FP64 comparisons against actual eager optimizer kernels on CPU."""
from copy import deepcopy
from math import sqrt
import inspect

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nanochat.gpt import GPT, GPTConfig
from nanochat.optim import (MuonAdamW, NonFiniteGradientError, _apply_muon, adamw_step_fused,
                            muon_step_fused, polar_express_coeffs, polar_express_coeffs_8)


def _fp64_polar(g, count, block=0):
    # Apply the scalar polynomial to singular values instead of the kernel's
    # matrix Gram products. No BF16/FP32 kernel or transposition branch here.
    x = g.double()
    rows = x.size(-2)
    row_rms = (x.square().sum((-2, -1), keepdim=True) / rows).sqrt()
    x = x * row_rms / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
    blocks = x.reshape(-1, block or rows, x.size(-1))
    u, s, vh = torch.linalg.svd(blocks, full_matrices=False)
    s = s / (1.01 * s.square().sum(-1, keepdim=True).sqrt() + 1e-6)
    for a, b, c in (polar_express_coeffs_8 if count == 8 else polar_express_coeffs[:count]):
        s = a * s + b * s**3 + c * s**5
    return ((u * s.unsqueeze(-2)) @ vh).reshape_as(g)


def _norm(x):
    return x.norm(dim=(-2, -1), keepdim=True)


def _fp64_muon(p, grad, m, v, steps, block):
    m = .95 * m + .05 * grad
    x = _fp64_polar(.05 * grad + .95 * m, steps, block)
    update = x * sqrt(min(x.shape[-2:])) / _norm(x).clamp_min(1e-6)
    v = .9 * v + .1 * update.square().mean(-1 if x.size(-2) >= x.size(-1) else -2,
                                            keepdim=True)
    scaled = update / v.clamp_min(1e-10).sqrt()
    g = scaled * _norm(update) / _norm(scaled).clamp_min(1e-10)
    return p - .02 * (g + .1 * p * ((p * g) >= 0)), m, v, x


class _Capture(TorchDispatchMode):
    """Read the last polynomial output before reshape, renormalization and NorMuon."""
    def __init__(self, count):
        super().__init__()
        self.products, self.count, self.raw = 0, count, None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.bmm.default:
            self.products += 1
        if (self.products == self.count * 3 and func == torch.ops.aten.add.Tensor
                and self.raw is None):
            self.raw = out.clone()
        return out


def _relative(actual, expected):
    return float((actual.double() - expected).norm() / expected.norm().clamp_min(1e-30))


def _compare_muon(rows, cols, scale, steps, bf16, block=0, rank1=False):
    rng = torch.Generator().manual_seed(139)
    p = torch.randn(2, rows, cols, generator=rng) * .02
    m, v = torch.zeros_like(p), torch.zeros(2, rows, 1) if rows >= cols else torch.zeros(2, 1, cols)
    rp, rm, rv = p.double(), m.double(), v.double()
    errors = []
    for iteration in range(4):
        grad = torch.randn(2, cols, rows, generator=rng).mT * scale
        if rank1:
            grad = grad[:, :1, :].expand_as(grad).clone()
        rp, rm, rv, raw = _fp64_muon(rp, grad.double(), rm, rv, steps, block)
        with _Capture(steps) as cap:
            inspect.unwrap(muon_step_fused)(grad, p, m, v, *map(torch.tensor, (.95, .02, .1, .9)),
                                            steps, -1 if rows >= cols else -2, bf16, block)
        assert cap.products == 3 * steps
        errors.append((_relative(cap.raw.reshape_as(raw), raw), _relative(p, rp),
                       _relative(m, rm), _relative(v, rv)))
    return torch.tensor(errors).amax(0).tolist()


_CASES = [(1, 1, 1., 0), (7, 7, 1., 0), (19, 5, 1., 0), (5, 19, 1., 0),
          (24, 8, 1., 4), (32, 128, 1., 0), (7, 13, 1e-10, 0),
          (13, 7, 1e16, 0), (3, 3, 0., 0)]

def _model_run(dtype, storage):
    torch.manual_seed(73)
    model = GPT(GPTConfig(n_layer=2, n_head=2, n_kv_head=1, n_embd=64, sequence_len=16,
                          vocab_size=128, compute_dtype=dtype, embedding_precision=storage))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    opt = model.setup_optimizer()
    flat = lambda seq: torch.cat([x.detach().float().flatten() for x in seq])
    params = [p for p in model.parameters() if p.requires_grad]
    grouped = [p for group in opt.param_groups for p in group["params"]]
    assert len(grouped) == len(set(grouped)) == len(params) and set(grouped) == set(params)
    table = model.transformer.wte.weight
    result = []
    for step in range(4):
        opt.zero_grad(set_to_none=True)
        ids = torch.arange(34).view(2, 17) + step
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.no_grad():
            logits = model(x).float()
        loss = model(x, y)
        loss.backward()
        before = flat(params)
        gradients = flat(p.grad for p in params)
        opt.step()
        result.append((loss.item(), logits, gradients, flat(params) - before,
                       opt.state[table]["exp_avg_sq"].float().clone(), flat(params)))
    return result


def _compare_models():
    baseline = _model_run("float32", "C")
    for dtype, storage in [("float32", "C"), ("bfloat16", "A"), ("bfloat16", "C")]:
        steps = _model_run(dtype, storage)
        for i, ((loss, logits, grads, delta, state, params), ref) in enumerate(zip(steps, baseline)):
            print(dtype, storage, i + 1, *(f"{v:.6g}" for v in (
                loss, grads.norm(), delta.norm(), state.norm(),
                _relative(logits, ref[1]), _relative(grads, ref[2]),
                _relative(delta, ref[3]), _relative(state, ref[4]), _relative(params, ref[5]))),
                int(((ref[2] != 0) & (grads == 0)).sum()), int(ref[2].count_nonzero()))
            assert torch.isfinite(grads).all() and torch.isfinite(params).all()
            assert grads.norm() > 0 and delta.norm() > 0
            if i == 0:
                assert _relative(logits, ref[1]) < .02
                assert _relative(grads, ref[2]) < .02
                assert _relative(delta, ref[3]) < .075
                assert _relative(state, ref[4]) < .05

@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("steps", [5, 8])
def test_muon_spectrum_momentum_and_four_updates(steps, bf16):
    for r, c, scale, block in _CASES + [(7, 7, -1., 0)]:
        errors = _compare_muon(r, c, abs(scale), steps, bf16, block, rank1=scale < 0)
        print("polar, param, momentum, variance", steps, bf16, r, c, scale, block, errors)
        # BF16 approximation envelope only. The FP32 formula must also pass.
        bounds = (3e-5, 1e-5, 2e-6, 3e-5) if not bf16 else (
            (.25, .06, 2e-6, .15) if steps == 5 else (.06, .025, 2e-6, .05))
        assert all(x <= bound for x, bound in zip(errors, bounds, strict=True)), errors


def test_four_step_model_precision():
    _compare_models()


def _adam(p, **kwargs):
    args = dict(kind="adamw", params=[p], lr=.01, betas=(.8, .95), eps=1e-10, weight_decay=.01)
    args.update(kwargs)
    return MuonAdamW([args])


def test_fp64_adam_reference_and_resume():
    p = torch.nn.Parameter(torch.linspace(-1, 1, 39).view(3, 13).T)
    opt = _adam(p)
    x, m, v = p.detach().double(), 0., 0.
    for t in range(1, 5):
        p.grad = torch.randn(p.shape, generator=torch.Generator().manual_seed(18 + t))
        g = p.grad.double()
        m, v = .8 * m + .2 * g, .95 * v + .05 * g.square()
        x = x * (1 - .01 * .01) - .01 * (m / (1 - .8**t)) / ((v / (1 - .95**t)).sqrt() + 1e-10)
        opt.step()
        actual = (p.detach(), opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])
        print("adam", t, [_relative(a, b) for a, b in zip(actual, (x, m, v))])
        for a, b in zip(actual, (x, m, v)):
            torch.testing.assert_close(a.double(), b, atol=2e-7, rtol=2e-6)
        if t == 2:
            q = torch.nn.Parameter(p.detach().clone())
            restored = _adam(q)
            restored.load_state_dict(deepcopy(opt.state_dict()), require_initialized=True)
        elif t > 2:
            q.grad = p.grad.clone()
            restored.step()
            assert torch.equal(q, p)
            assert restored.state[q]["step"] == t
            for name in ("exp_avg", "exp_avg_sq"):
                assert torch.equal(restored.state[q][name], opt.state[p][name])


@pytest.mark.parametrize("bad", [{"eps": 0}, {"betas": (.8, 1 - 1e-9)}, {"betas": (.8, 1.)},
                                {"eps": float("nan")}, {"lr": 1e38, "betas": (.99, .9),
                                                        "weight_decay": 0.}])
def test_invalid_fp32_adam_coefficients_rejected_before_mutation(bad):
    p = torch.nn.Parameter(torch.ones(1))
    opt = _adam(p)
    p.grad = torch.zeros_like(p)
    saved = deepcopy(opt.state_dict())
    saved["param_groups"][0].update(bad)
    with pytest.raises(ValueError, match="checkpoint"):
        opt.load_state_dict(saved)
    opt.param_groups[0].update(bad)
    with pytest.raises(ValueError):
        opt.step()
    assert not opt.state and p.item() == 1 and opt.last_step_stats is None


def test_removed_fp16_optimizer_parameters_are_rejected():
    p = torch.nn.Parameter(torch.ones(1, dtype=torch.float16))
    p.grad = torch.full_like(p, 2000)
    opt = _adam(p)
    with pytest.raises(ValueError, match="FP16 optimizer parameters are unsupported"):
        opt.step()
    assert not opt.state and p.item() == 1
    opt = _adam(p, state_dtype="float32")
    with pytest.raises(ValueError, match="FP16 optimizer parameters are unsupported"):
        opt.step()
    assert not opt.state and p.item() == 1


def test_adam_square_overflow_is_atomic():
    p = torch.nn.Parameter(torch.ones(1))
    opt = _adam(p)
    p.grad = torch.full_like(p, 2e19)
    with pytest.raises(NonFiniteGradientError):
        opt.step()
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    with torch.no_grad(), pytest.raises(NonFiniteGradientError):
        inspect.unwrap(adamw_step_fused)(p, p.grad, m, v,
                                         *map(torch.tensor, (1., .01, .8, .95, 1e-10, 0.)))
    assert not opt.state and p.item() == 1 and m.item() == v.item() == 0
    p.grad.fill_(1.84e19)
    opt.step()
    assert p.item() < 1 and torch.isfinite(opt.state[p]["exp_avg_sq"]).all()


def test_low_precision_updates_and_accumulation():
    # Report BF16 rounding separately from missing optimizer steps. FP32 is
    # the reference storage policy for very small updates.
    for dtype in (torch.bfloat16, torch.float32):
        p = torch.nn.Parameter(torch.ones(1, dtype=dtype))
        opt = _adam(p, lr=1e-5, betas=(.8, .995), weight_decay=.001)
        for _ in range(32):
            opt.zero_grad(set_to_none=True)
            p.float().sum().backward()
            opt.step()
        state = opt.state[p]
        assert state["step"] == 32 and state["exp_avg_sq"].item() > 0.
        opt.zero_grad(set_to_none=True)
        for _ in range(512):
            p.float().sum().backward()
        print(dtype, p.item(), state["exp_avg"].item(), state["exp_avg_sq"].item(), p.grad.item())
        if dtype == torch.float32:
            assert p.item() < 1 and p.grad.item() == 512


def test_bad_muon_momentum_rejected_before_late_group_update():
    p = torch.nn.Parameter(torch.ones(2, 2))
    q = torch.nn.Parameter(torch.ones(2, 2))
    opt = _adam(p)
    opt.add_param_group(dict(kind="muon", params=[q], lr=.02, ns_steps=5, weight_decay=0.,
                             momentum=float("inf"), beta2=.9))
    p.grad, q.grad = torch.ones_like(p), torch.ones_like(q)
    with pytest.raises(ValueError, match="Muon momentum"):
        opt.step()
    assert not opt.state and (p == 1).all() and (q == 1).all()


def test_group_coverage_and_duplicate_defense():
    for extra in ({}, {"mtp_attention": True}, {"ffn_activation": "swiglu"}):
        model = GPT(GPTConfig(n_layer=2, n_head=2, n_kv_head=1, n_embd=64, sequence_len=16,
                              vocab_size=128, compute_dtype="float32", **extra))
        opt = model.setup_optimizer()
        assigned = {}
        for group in opt.param_groups:
            for p in group["params"]:
                assert p not in assigned and p.requires_grad
                assigned[p] = group["kind"]
                if group["kind"] == "muon":
                    assert p.ndim == 2
        assert set(assigned) == {p for p in model.parameters() if p.requires_grad}
        for name, p in model.named_parameters():
            if p.requires_grad:
                matrix = name.startswith(("transformer.h.", "mtp_layer."))
                assert assigned[p] == ("muon" if matrix else "adamw"), name
    p = torch.nn.Parameter(torch.ones(1))
    opt = _adam(p)
    opt.param_groups[0]["params"].append(p)
    p.grad = torch.ones_like(p)
    with pytest.raises(ValueError, match="Duplicate"):
        opt.step()
    assert p.item() == 1 and not opt.state


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cautious_decay_does_not_lose_the_sign_when_the_product_underflows(dtype):
    p = torch.tensor([[1e-25, 1e-25, -1e-25, -1e-25, 1e-25]], dtype=dtype)
    g = torch.tensor([[1e-25, -1e-25, 1e-25, -1e-25, 0]], dtype=dtype)
    assert (p * g == 0).all()
    old = p.clone()
    lr, wd = torch.tensor(.125), torch.tensor(.5)
    should_decay = torch.tensor([[True, False, False, True, True]])
    expected = old - (lr * g + lr * wd * old * should_decay)
    _apply_muon(g, p, lr, wd)
    torch.testing.assert_close(p, expected, rtol=0, atol=0)
