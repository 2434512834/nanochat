import copy
import json

import pytest
import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.optim import MuonAdamW, NonFiniteGradientError


def make_optimizer(params):
    return MuonAdamW([dict(kind="muon", params=params, lr=.02, momentum=.95,
                           ns_steps=5, beta2=.9, weight_decay=.1)])


@pytest.mark.parametrize("chunk", [-1, 1, True, 1.5, None])
def test_invalid_chunk(chunk):
    p = torch.nn.Parameter(torch.ones(2, 2))
    p.grad = torch.ones_like(p)
    opt = make_optimizer([p])
    opt.muon_update_chunk = chunk
    with pytest.raises(ValueError, match="muon_update_chunk"):
        opt.step()
    assert not opt.state


def test_bad_last_chunk_prevents_all_updates():
    params = [torch.nn.Parameter(torch.ones(8, 8)) for _ in range(5)]
    for p in params:
        p.grad = torch.ones_like(p)
    params[-1].grad[0, 0] = torch.nan
    opt = make_optimizer(params)
    opt.muon_update_chunk = 2
    with pytest.raises(NonFiniteGradientError):
        opt.step()
    assert not opt.state and all(torch.all(p == 1) for p in params)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
@pytest.mark.parametrize("matched", [False, True], ids=["trajectory", "matched"])
def test_chunked_fp32_update_and_reload(device, matched):
    if device != "cpu":
        return _compare_trajectories(device, matched, "float32", 2)
    # Even two unchunked CPU runs can drift with parallel reductions. Isolate
    # chunking from thread scheduling without changing the FP32 tolerances.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        _compare_trajectories(device, matched, "float32", 2)
    finally:
        torch.set_num_threads(threads)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="requires CUDA BF16")
@pytest.mark.parametrize("matched", [False, True], ids=["trajectory", "matched"])
def test_chunked_bf16_update_and_reload(matched):
    _compare_trajectories("cuda", matched, "bfloat16", 4)


def _compare_trajectories(device, matched, dtype, chunk_size):
    torch.manual_seed(42)
    model = GPT(GPTConfig(n_layer=3, n_embd=64, n_head=4, n_kv_head=4, sequence_len=32,
                          dsa_top_k=8, ffn_activation="swiglu", vocab_size=128,
                          compute_dtype=dtype)).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    models = [model, copy.deepcopy(model)]
    optimizers = [m.setup_optimizer() for m in models]
    for i in range(3):
        # Diagnose the per-update error separately from drift through the model.
        # Keep the independent trajectory as a separate strict acceptance gate.
        if matched:
            models[1].load_state_dict(models[0].state_dict())
            if i:
                optimizers[1].load_state_dict(copy.deepcopy(optimizers[0].state_dict()), require_initialized=True)
        x = torch.randint(128, (2, 32), device=device)
        y = x.roll(-1, 1)
        y[:, 15] = -1
        docs = torch.arange(32, device=device).expand_as(x) // 16
        runs = []
        for chunk, m, opt in zip((0, chunk_size), models, optimizers):
            opt.muon_update_chunk = chunk
            opt.set_gradient_policy(.1)
            opt.zero_grad(set_to_none=True)
            logits = m(x, document_ids=docs)
            losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-1, reduction="none")
            (losses.sum()/y.ne(-1).sum()).backward()
            grads = [p.grad.clone() for p in m.parameters()]
            before = [p.detach().clone() for p in m.parameters()]
            opt.step()
            # AdamW operates on the original gradient and clips it in place.
            # Muon operates on a private stack, which must never alias p.grad.
            muon = {id(p) for group in opt.param_groups if group["kind"] == "muon"
                    for p in group["params"]}
            for grad, p in zip(grads, m.parameters()):
                expected = grad if id(p) in muon else grad * opt.last_step_stats["clip_coefficient"]
                assert torch.equal(expected, p.grad)
            runs.append((logits.detach(), losses.detach(), grads,
                         [p.detach()-old for p, old in zip(m.parameters(), before)],
                         copy.deepcopy(opt.state_dict())))
        # Group metadata includes strings. Compare it exactly, and compare the
        # tensor-valued state and full forward/backward with the FP32 thresholds.
        assert runs[0][-1].pop("param_groups") == runs[1][-1].pop("param_groups")
        # torch.testing.assert_close has no comparison pair for torch.dtype.
        for key, state in runs[0][-1]["state"].items():
            if "master_dtype" in state:
                assert state.pop("master_dtype") == runs[1][-1]["state"][key].pop("master_dtype")
        _report_errors(runs, list(dict(model.named_parameters())), device, dtype, matched, i + 1)
        torch.testing.assert_close(*runs, rtol=1e-5, atol=1e-6)
        if i == 1:
            saved = copy.deepcopy(optimizers[1].state_dict())
            optimizers[1] = models[1].setup_optimizer()
            optimizers[1].load_state_dict(saved, require_initialized=True)


def _report_errors(runs, names, device, dtype, matched, step):
    """Print absolute max and global relative L2 without changing the acceptance test."""
    def summarize(pairs):
        worst, location, numerator, denominator = -1., None, 0., 0.
        for name, a, b in pairs:
            diff = b.double() - a.double()
            peak = diff.abs().max().item()
            if peak > worst:
                worst, location = peak, name
            numerator += diff.square().sum().item()
            denominator += a.double().square().sum().item()
        return dict(max_abs=worst, tensor=location, relative_l2=(numerator / max(denominator, 1e-30)) ** .5)

    report = dict(device=device, dtype=dtype, matched=matched, step=step)
    for i, field in enumerate(("logits", "loss", "gradient", "update")):
        a, b = runs[0][i], runs[1][i]
        report[field] = summarize([(field, a, b)] if i < 2 else zip(names, a, b, strict=True))
    a, b = (r[-1]["state"] for r in runs)
    report["optimizer"] = summarize((f"{k}.{key}", value, b[k][key]) for k, state in a.items()
                                    for key, value in state.items() if torch.is_tensor(value))
    report["backout"] = summarize((n, a, b) for n, a, b in zip(names, runs[0][3], runs[1][3], strict=True)
                                  if "backout_lambda" in n)
    print("muon_error", json.dumps(report))


def test_update_report_includes_backout_and_rejects_broadcast(monkeypatch, capsys):
    from scripts import d32_numeric

    states = {i: {"backout_lambda": torch.tensor([0.25 * i]), "matrix": torch.eye(2) * i,
                  "counter": torch.tensor(i)} for i in (1, 2)}
    monkeypatch.setattr(d32_numeric, "weights", lambda root, step: states[step])
    d32_numeric.updates(None)
    report = json.loads(capsys.readouterr().out)
    assert report["non_matrix_update_l2"] == {"backout_lambda": 0.25}
    assert report["update_l2"]["matrix"] == pytest.approx(2 ** 0.5)
    states[2]["backout_lambda"] = torch.zeros(2)
    with pytest.raises(ValueError, match="backout_lambda"):
        d32_numeric.updates(None)
