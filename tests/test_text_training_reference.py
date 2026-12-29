"""Independent FP64 reference for the native dense training objective."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from nanochat.gpt import GPT, GPTConfig


def _rms(x):
    return x * (x.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps).rsqrt()


def _native_logits(model, tokens, documents):
    config = model.config
    batch, length = tokens.shape
    head_dim = config.n_embd // config.n_head
    position = torch.arange(length, dtype=torch.float64)
    starts = torch.cat((torch.ones_like(documents[:, :1], dtype=torch.bool),
                        documents[:, 1:] != documents[:, :-1]), dim=1)
    segments = starts.cumsum(dim=1)
    visible = (segments[:, :, None] == segments[:, None, :]) & (position[:, None] >= position)
    phase = position[:, None] * 100_000 ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)

    def linear(x, weight):
        return x @ weight.double().T

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        c, s = phase.cos()[None, :, None, :], phase.sin()[None, :, None, :]
        return torch.cat((a * c + b * s, b * c - a * s), dim=-1)

    w = dict(model.named_parameters())
    embedded = _rms(w["transformer.wte.weight"].double()[tokens])
    smear = w["smear_lambda"].double() * linear(embedded[:, 1:, :24], w["smear_gate.weight"]).sigmoid()
    x0 = torch.cat((embedded[:, :1], embedded[:, 1:] + smear * embedded[:, :-1] * (~starts[:, 1:, None])), 1)
    x = x0
    backout = None
    for layer in range(config.n_layer):
        prefix = f"transformer.h.{layer}"
        x = w["resid_lambdas"][layer].double() * x + w["x0_lambdas"][layer].double() * x0
        norm = _rms(x)
        q, k, v = (linear(norm, w[f"{prefix}.attn.c_{name}.weight"]).reshape(batch, length, heads, head_dim)
                   for name, heads in (("q", config.n_head), ("k", config.n_kv_head), ("v", config.n_kv_head)))
        q, k = _rms(rotate(q)) * 1.2, _rms(rotate(k)) * 1.2
        ratio = config.n_head // config.n_kv_head
        k, v = k.repeat_interleave(ratio, dim=2), v.repeat_interleave(ratio, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", q, k) / head_dim**0.5
        weights = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
        att = torch.einsum("bhts,bshd->bthd", weights, v).reshape(batch, length, -1)
        x = x + linear(att, w[f"{prefix}.attn.c_proj.weight"])
        norm = _rms(x)
        gate = linear(norm, w[f"{prefix}.mlp.c_gate.weight"])
        value = linear(norm, w[f"{prefix}.mlp.c_fc.weight"])
        x = x + linear(F.silu(gate) * value, w[f"{prefix}.mlp.c_proj.weight"])
        if layer == (config.n_layer - 1) // 2:
            backout = x
    x = x - w["backout_lambda"].double() * backout
    logits = linear(_rms(x), w["lm_head.weight"][:config.vocab_size])
    return 15 * (logits / 15).tanh()


def test_native_gqa_logits_loss_gradients_and_update_against_fp64(record_property):
    with torch.random.fork_rng():
        torch.manual_seed(342)
        config = GPTConfig(n_layer=2, n_head=2, n_kv_head=1, n_embd=64, vocab_size=35,
                           sequence_len=8, window_pattern="L", ffn_hidden_dim=96, ffn_activation="swiglu",
                           embedding_precision="C", compute_dtype="float32")
        model = GPT(config)
        model.init_weights()
        model.configure_attention_backend("cpu", "sdpa")
        for block in model.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=0.025)
            torch.nn.init.normal_(block.mlp.c_proj.weight, std=0.025)
        torch.nn.init.constant_(model.smear_lambda, 0.2)
        reference = deepcopy(model)

    stream = torch.tensor([[0, 2, 3, 0, 5, 0, 7, 8, 9], [0, 11, 0, 13, 14, 15, 16, 17, 18]])
    docs = torch.tensor([[0, 0, 0, 1, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1, 1, 1]])
    inputs, documents = stream[:, :-1], docs[:, :-1]
    keep = docs[:, :-1] == docs[:, 1:]
    targets = stream[:, 1:].masked_fill(~keep, -1)
    assert int(keep.sum()) == 13
    expected_logits = _native_logits(reference, inputs, documents)
    logits = model(inputs, document_ids=documents)
    assert logits.shape[-1] == config.vocab_size
    torch.testing.assert_close(logits, expected_logits.float(), rtol=2e-5, atol=1e-6)
    model.eval()
    torch.testing.assert_close(model(inputs, document_ids=documents), logits, rtol=0, atol=0)
    model.train()

    expected_scores = expected_logits[keep]
    expected = expected_scores.logsumexp(-1) - expected_scores.gather(1, targets[keep][:, None]).squeeze(1)
    actual = model(inputs, targets, document_ids=documents, loss_reduction="none").view_as(targets)
    torch.testing.assert_close(actual[keep], expected.float(), rtol=2e-6, atol=1e-6)
    assert not actual[~keep].count_nonzero()
    summed = sum(model(x, y, document_ids=d, loss_reduction="sum")
                 for x, y, d in zip(inputs.split(1), targets.split(1), documents.split(1), strict=True))
    torch.testing.assert_close(summed, expected.sum().float(), rtol=2e-6, atol=1e-6)
    (summed / keep.sum()).backward()
    expected.mean().backward()

    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    optimizers = [m.setup_optimizer(weight_decay=0) for m in (model, reference)]
    gradient_errors = []
    for name, param in model.named_parameters():
        expected_grad = reference.get_parameter(name).grad
        torch.testing.assert_close(param.grad, expected_grad, rtol=5e-4, atol=3e-7)
        if param.grad is not None:
            gradient_errors.append((param.grad - expected_grad).abs().max().item())
            # Compare optimizer state with identical inputs after independently
            # checking the gradients. Near-zero gradients are ill-conditioned
            # in the first adaptive update. Separate kernel tests use FP64
            # references for the AdamW and Muon update formulas themselves.
            param.grad.copy_(expected_grad)
    for optimizer in optimizers:
        optimizer.step()
    for name, param in model.named_parameters():
        other_param = reference.get_parameter(name)
        torch.testing.assert_close(param.detach() - before[name], other_param.detach() - before[name], rtol=0, atol=0)
    assert any(not torch.equal(param, before[name]) for name, param in model.named_parameters())
    record_property("gradient_max_absolute_error", max(gradient_errors))
    states = [opt.state_dict()["state"] for opt in optimizers]
    assert states[0] and states[0].keys() == states[1].keys()
    for key, values in states[0].items():
        for field, actual in values.items():
            torch.testing.assert_close(actual, states[1][key][field], rtol=0, atol=0)
