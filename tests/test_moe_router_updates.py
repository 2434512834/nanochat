"""Regression checks for MoE penalties and optimizer boundaries."""
import random
from types import SimpleNamespace

import pytest
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes import policy
from nanochat.training_routes.experts import finish_routing
from nanochat.training_routes.parallel import StageGroup


def _model(bias_rate=0.):
    torch.manual_seed(3)
    model = GPT(GPTConfig(sequence_len=8, n_layer=1, n_head=4, n_kv_head=4, n_embd=32,
                          vocab_size=64, compute_dtype="float32", experts=4, router_bias_rate=bias_rate))
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    return model, model.transformer.h[0].mlp


@pytest.mark.parametrize("balance,z", [(.01, 0.), (0., 1e-10)])
def test_router_penalty_finite_before_weighting(balance, z):
    model, layer = _model()
    with torch.no_grad():
        layer.router.weight.copy_(model.transformer.wte.weight[1].expand_as(layer.router.weight) * 1e18)
    tokens = torch.ones(1, 8, dtype=torch.long)
    main = model(tokens, tokens, loss_reduction="sum").detach()
    seen = []
    handle = layer.router.register_forward_hook(lambda m, i, o: seen.append(o))
    try:
        loss = model(tokens, tokens, loss_reduction="sum", router_balance=balance, router_z_loss=z)
    finally:
        handle.remove()
    logits, = seen
    assert torch.isfinite(logits).all() and logits.min() > 2e19
    # The four logits are tied. Log-normalizer derivative is 1/4 for each expert.
    log_z = logits[:, 0].detach().double() + torch.log(torch.tensor(4., dtype=torch.double))
    reference = main + balance * tokens.numel() + z * log_z.square().sum()
    assert loss.dtype == main.dtype and torch.isfinite(loss)
    torch.testing.assert_close(loss, reference.float())
    logits.retain_grad()
    loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    if z:
        expected = (2 * z * log_z[:, None] / 4).float().expand_as(logits)
        torch.testing.assert_close(logits.grad, expected)


def test_tied_logits_z_loss_gradient():
    _, layer = _model()
    with torch.no_grad():
        layer.router.weight.fill_(1e8 / 32)
    x = torch.ones(1, 1, 32)
    _, _, z = layer(x, report=True)
    z.backward()
    torch.testing.assert_close(layer.router.weight.grad, torch.full_like(layer.router.weight, 5e7))


def test_empty_route_report_is_connected_zero():
    _, layer = _model()
    x = torch.empty(1, 0, 32, requires_grad=True)
    y, balance, z = layer(x, report=True)
    assert y.shape == x.shape and balance == 0 and z == 0
    (balance + z).backward()
    assert not layer.router.weight.grad.any()


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), -.01])
@pytest.mark.parametrize("option", ["router_balance", "router_z_loss"])
def test_model_rejects_invalid_router_loss_weights(option, weight):
    model, _ = _model()
    tokens = torch.ones(1, 8, dtype=torch.long)
    with pytest.raises(ValueError, match="finite nonnegative"):
        model(tokens, tokens, loss_reduction="sum", **{option: weight})


@pytest.mark.parametrize("common", [0., 1e8, 2e19, -2e19])
def test_z_and_balance_against_independent_fp64_gradients(common):
    _, layer = _model()
    logits = (torch.eye(4) * 2 + common).float()
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, :4].copy_(logits.T)
    x = torch.eye(32)[:4].unsqueeze(0)
    _, balance, z_loss = layer(x, report=True)
    high = logits.double()
    probability = high.softmax(dim=-1)
    log_z = high.logsumexp(dim=-1)
    loads = torch.bincount(logits.argmax(dim=-1) if common == 0 else logits.topk(1).indices.flatten(),
                           minlength=4).double() / 4
    mean_prob = probability.mean(dim=0)
    expected_balance = 4 * (loads * mean_prob).sum()
    expected_grad = probability * (loads - (probability * loads).sum(dim=-1, keepdim=True))
    balance_grad = torch.autograd.grad(balance, layer.router.weight, retain_graph=True)[0][:, :4].T
    z_grad = torch.autograd.grad(z_loss, layer.router.weight)[0][:, :4].T
    torch.testing.assert_close(balance.double(), expected_balance, rtol=2e-7, atol=2e-7)
    torch.testing.assert_close(z_loss, log_z.square().mean(), rtol=2e-7, atol=2e-7)
    torch.testing.assert_close(balance_grad.double(), expected_grad, rtol=1e-6, atol=2e-7)
    torch.testing.assert_close(z_grad.double(), 2 * log_z[:, None] * probability / 4, rtol=2e-7, atol=2e-7)
    assert balance.item() == pytest.approx(1.)


def test_router_loss_components_preserve_objective_and_valid_target_normalization():
    model, layer = _model()
    inputs = torch.arange(1, 9).unsqueeze(0)
    labels = inputs.roll(-1, dims=1)
    labels[:, -2:] = -1
    logits = []
    with layer.router.register_forward_hook(lambda _module, _inputs, output: logits.append(output.detach().double())):
        total, parts = model(inputs, labels, loss_reduction="sum", return_loss_components=True,
                             router_balance=.01, router_z_loss=.001)
    logits, = logits
    ce = model(inputs, labels, loss_reduction="sum").detach().double()
    exact_total = model(inputs, labels, loss_reduction="sum", router_balance=.01, router_z_loss=.001)
    load = torch.bincount(logits.topk(1).indices.flatten(), minlength=4).double() / logits.size(0)
    balance = 4 * (load * logits.softmax(dim=-1).mean(dim=0)).sum()
    z = logits.logsumexp(dim=-1).square().mean()
    expected = torch.stack((ce, balance * 6, z * 6, ce.new_zeros(()), ce.new_zeros(())))
    torch.testing.assert_close(parts, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(total, exact_total, atol=0, rtol=0)
    assert not parts.requires_grad


def test_rlvr_commits_each_policy_epoch(monkeypatch):
    model, layer = _model(bias_rate=.1)
    with torch.no_grad():
        layer.router.weight.zero_()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    args = SimpleNamespace(**{**policy.DEFAULTS, "policy_epochs": 2}, group_size=2,
                           advantage="grpo", prefetch_groups=0, device="cpu")
    first = ([1, 2, 3], [2, 3, 4])
    second = ([1, 2, 5], [2, 5, 6])
    monkeypatch.setattr(policy, "sample_group", lambda *a: [(first, 1.), (second, 0.)])
    policy.policy_update(model, None, [(first,)], random.Random(42), 8, args, None,
                         {(1,): ("exact",)}, StageGroup(args), torch.device("cpu"),
                         None, 0., optimizer)
    # The inner step is complete. The outer stage owns the final optimizer update.
    assert optimizer.state[layer.router.weight]["step"] == 1
    assert layer.route_bias.count_nonzero() == 4
    assert layer.pending_counts.sum() == 6
    assert layer.pending_counts[layer.route_bias.argmin()] == 0
    optimizer.step()
    finish_routing(model)
    assert layer.pending_counts is None
    assert optimizer.state[layer.router.weight]["step"] == 2
