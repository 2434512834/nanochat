"""Independent CPU oracles for cancellation in GDN and DSA gradient reductions."""
from collections import defaultdict
import math

import pytest
import torch
import torch.nn.functional as F

from nanochat.attention.delta_chunk import chunk_delta
from nanochat.gpt import GPT, GPTConfig
from nanochat.layer_monitor import LayerMonitor


@pytest.fixture
def single_thread():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(previous)


def _inputs(t):
    # Preserve the historical generator, order of draws, loss vector and output gate.
    rng = torch.Generator().manual_seed(20261225 + t)
    values = (torch.randn(2, t, 384, generator=rng),
              -torch.rand(2, t, 2, 1, generator=rng),
              torch.rand(2, t, 1, 2, generator=rng),
              torch.empty(384, 4).uniform_(-.5, .5, generator=rng),
              torch.randn(2, t, 128, generator=rng))
    return values, torch.randn(2, t, 2, 64, generator=rng)


def _serial(raw, decay, beta, taps, gate):
    """No block solver. Apply the four convolution taps in chronological order."""
    state = raw.new_zeros(2, 2, 64, 64)
    history = [torch.zeros_like(raw[:, 0])] * 3
    ys = []
    for i, frame in enumerate(raw.unbind(1)):
        history.append(frame)
        x = sum(value * taps[:, j] for j, value in enumerate(history))
        del history[0]
        q, k, v = F.silu(x).reshape(2, 3, 2, 64).unbind(1)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        state = state * decay[:, i].exp().unsqueeze(-1)
        delta = beta[:, i, 0, :, None] * (v - (k[..., None] * state).sum(-2))
        state = state + k[..., None] * delta.unsqueeze(-2)
        ys.append((state * q[..., None]).sum(-2) / 8)
    y = torch.stack(ys, dim=1)
    return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * F.silu(gate.view_as(y))


def _vjp(values, vector, *, serial, dtype):
    inputs = tuple(x.detach().to(dtype).requires_grad_() for x in values)
    if serial:
        y = _serial(*inputs)
    else:
        raw, decay, beta, taps, gate = inputs
        y, _, _ = chunk_delta(raw, decay, beta, raw.new_zeros(2, 2, 64, 64),
                              raw.new_zeros(2, 3, 384), None, taps)
        y = F.rms_norm(y, (64,), eps=1e-6) * F.silu(gate.view_as(y))
    grads = torch.autograd.grad(y, inputs, vector.to(dtype))
    return dict(zip(("output", "raw", "log_decay", "beta", "taps", "gate"), (y.detach(), *grads)))


@pytest.mark.parametrize("length", [7, 8, 127, 128, 129])
def test_gdn_chunk_vjp_against_double_recurrence(single_thread, length):
    inputs, vec = _inputs(length)
    observed = _vjp(inputs, vec, serial=False, dtype=torch.float32)
    oracle = _vjp(inputs, vec, serial=True, dtype=torch.float64)
    for key, expected in oracle.items():
        actual = observed[key].double()
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4,
                                   msg=lambda detail: f"{key}: {detail}")
    shifted = observed["log_decay"].roll(1, dims=1).double()
    assert not torch.allclose(shifted, oracle["log_decay"], atol=2e-5, rtol=1e-4)
    if length == 127:
        # At this entry, terms of opposite signs nearly cancel. Verify the
        # derivative with a centered perturbation independent of autograd.
        def objective(h):
            data = [x.double() for x in inputs]
            data[3][203, 0] += h
            return (_serial(*data) * vec.double()).sum().item()
        derivative = (objective(1e-5) - objective(-1e-5)) / 2e-5
        assert math.isclose(oracle["taps"][203, 0].item(), derivative, abs_tol=1e-7)


def _norms():
    torch.random.default_generator.manual_seed(42)
    model = GPT(GPTConfig(n_layer=2, n_head=4, n_kv_head=4, n_embd=128,
                          sequence_len=128, vocab_size=512, dsa_top_k=16,
                          dsa_backward="visible", compute_dtype="float32", window_pattern="L",
                          smear=True, backout=True, residual_lambda=True))
    model.init_weights()
    for layer in model.transformer.h:
        torch.nn.init.normal_(layer.attn.c_proj.weight, std=.04)
        layer.attn.full_sequence_backend = "torch"
    model.configure_attention_backend("cpu", "sdpa")
    opt = model.setup_optimizer()
    opt.set_gradient_policy(.5)
    monitor = LayerMonitor(model)
    x = torch.randint(512, (17, 2, 129))[0]
    with monitor.sample():
        loss = model(x[:, :-1], targets=x[:, 1:])
    loss.backward()
    before = {name: p.grad.clone() for name, p in model.named_parameters()}
    monitor.before_step()
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, before[name], rtol=0, atol=0)
        layer = name.split(".")[2] if name.startswith("transformer.h.") else "outside"
        groups[layer, "index" if ".attn.index_" in name else "trunk"].append(p)
    assert len(groups) == 5
    params = [id(p) for ps in groups.values() for p in ps]
    assert len(set(params)) == len(params)
    assert sorted(params) == sorted(id(p) for g in opt.param_groups for p in g["params"])
    grouped = math.fsum(torch.stack(torch._foreach_norm([p.grad for p in ps], 2,
                                                       dtype=torch.float64)).norm().item()**2
                        for ps in groups.values())
    flat = math.fsum(g.double().square().sum().item() for g in before.values())
    reduced = []
    for group in opt.param_groups:
        grads = [p.grad for p in group["params"]]
        reduced.extend([torch.stack(grads)] if group["kind"] == "muon" else grads)
    # Independent CPU reference: accumulate squares before rounding each
    # vector norm to FP32. The final optimizer result must still match exactly.
    expected = torch.stack([g.double().square().sum().sqrt().float() for g in reduced]).square().sum().sqrt()
    with torch.compiler.set_stance("force_eager"):
        opt.step()
    stats = opt.last_step_stats
    metrics = monitor.finish(loss.item(), stats["clip_coefficient"])["metrics"]
    for i in range(2):
        assert metrics[f"{i}.sample_update_norm"] > 0
    assert math.isclose(grouped, flat, rel_tol=1e-11)
    assert expected.item() == stats["global_grad_norm"] > 0
    return grouped, stats["global_grad_norm"]**2


def test_dsa_monitor_and_muon_reductions_match_their_own_precision(single_thread):
    _norms()
