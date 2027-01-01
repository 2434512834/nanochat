"""Independent decoder and momentum reference, without SDPA or production geometry helpers."""
import json
import pytest
import torch

from nanochat.gpt import GPT, GPTConfig


def reference(p, tokens, targets, docs, kv, activation):
    # Match the *specified FP32* epsilon; changing precision must not change this equation.
    def rms(v):
        return v / (v.square().mean(-1, keepdim=True) + 2.0**-23).sqrt()

    b, t = tokens.shape
    positions = torch.arange(t).expand(b, -1)
    if docs is None:
        segment = torch.zeros_like(tokens)
    else:
        segment = torch.cat([torch.zeros(b, 1, dtype=torch.long),
                             (docs[:, 1:] != docs[:, :-1]).long()], 1).cumsum(1)
    same = segment[:, :, None] == segment[:, None, :]
    distance = positions[:, :, None] - positions[:, None, :]
    causal = same & (distance >= 0)
    angle = positions[..., None, None] * (100000.0 ** (-torch.arange(4, dtype=torch.float64) / 4))

    def rotate(v):
        a, z = v.chunk(2, dim=-1)
        return torch.cat((a * angle.cos() - z * angle.sin(), z * angle.cos() + a * angle.sin()), -1)

    x = rms(p["transformer.wte.weight"][tokens])
    gate = (x[:, 1:, :24] @ p["smear_gate.weight"].T).sigmoid() * p["smear_lambda"]
    inside = (segment[:, 1:] == segment[:, :-1]).unsqueeze(-1)
    x = x0 = torch.cat([x[:, :1], x[:, 1:] + inside * gate * x[:, :-1]], 1)
    hidden = []
    for layer in range(2):
        def linear(name, v):
            return v @ p[f"transformer.h.{layer}.{name}.weight"].T

        x = p["resid_lambdas"][layer] * x + p["x0_lambdas"][layer] * x0
        z = rms(x)
        q = rms(rotate(linear("attn.c_q", z).reshape(b, t, 4, 8))) * 1.2
        k = rms(rotate(linear("attn.c_k", z).reshape(b, t, kv, 8))) * 1.2
        v = linear("attn.c_v", z).reshape(b, t, kv, 8)
        mask = causal & (distance <= 3) if layer == 0 else causal
        heads = []
        # Explicit contiguous query-to-KV ownership; no broadcast or repeat helper.
        for h in range(4):
            owner = h // (4 // kv)
            scores = q[:, :, h] @ k[:, :, owner].transpose(-1, -2) / 8**0.5
            weights = scores.masked_fill(~mask, -torch.inf).softmax(-1)
            heads.append(weights @ v[:, :, owner])
        x = x + linear("attn.c_proj", torch.cat(heads, -1))
        z = rms(x)
        up = linear("mlp.c_fc", z)
        if activation == "swiglu":
            g = linear("mlp.c_gate", z)
            up = up * g * g.sigmoid()
        else:
            up = up.clamp_min(0).square()
        x = x + linear("mlp.c_proj", up)
        hidden.append(x)
    last = rms(x - p["backout_lambda"] * hidden[0])
    logits = 15 * torch.tanh((last @ p["lm_head.weight"][:67].T) / 15)
    valid = targets != -1
    selected = logits[valid]
    loss = (selected.logsumexp(1) - selected.gather(1, targets[valid].unsqueeze(1)).squeeze(1)).mean()
    return logits, loss, hidden


def errors(actual, expected):
    d = (actual.detach().double() - expected.detach()).abs()
    return [d.max().item(), (d.norm() / expected.detach().norm().clamp_min(1e-30)).item()]


def flat(items):
    return torch.cat([value.detach().reshape(-1).double() for value in items])


def compare(kv, activation, packed, nonzero):
    torch.manual_seed(42)
    cfg = GPTConfig(n_embd=32, n_layer=2, n_head=4, n_kv_head=kv, sequence_len=16,
                    vocab_size=67, window_pattern="SL", short_window=3, ffn_hidden_dim=72,
                    ffn_activation=activation, compute_dtype="float32", embedding_precision="C",
                    smear=True, backout=True, residual_lambda=True)
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device="cpu")
    model.init_weights()
    model.configure_attention_backend("cpu", "sdpa")
    model.train()
    assert model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr()
    with torch.no_grad():
        for block in model.transformer.h:
            for proj in (block.attn.c_proj, block.mlp.c_proj):
                assert torch.count_nonzero(proj.weight) == 0
                if nonzero:
                    proj.weight.normal_(0, 0.04)
        if nonzero:
            model.smear_lambda.fill_(0.21)
    params = dict(model.named_parameters())
    p = {k: v.detach().double().requires_grad_() for k, v in params.items()}
    momentum = {k: torch.zeros_like(v) for k, v in p.items()}
    initial = flat(params.values())
    lr = 0.04
    opt = torch.optim.SGD(params.values(), lr=lr, momentum=0.8, foreach=False)
    docs = None
    if packed:
        docs = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 0, 0, 2, 2, 2, 2],
                             [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2]])
    kwargs = dict(document_ids=docs)
    rows = []
    for step in range(4):
        batch = torch.randint(0, 67, (2, 14))
        tokens, targets = batch[:, :-1], batch[:, 1:].clone()
        targets[:, ::5] = -1
        if packed:
            targets[:, :-1].masked_fill_(docs[:, 1:] != docs[:, :-1], -1)
        opt.zero_grad(set_to_none=True)
        states = []
        hooks = [block.register_forward_hook(lambda _m, _x, out: states.append(out.detach()))
                 for block in model.transformer.h]
        try:
            with torch.no_grad():
                logits = model(tokens, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
        loss = model(tokens, targets=targets, **kwargs)
        want, ref_loss, hidden = reference(p, tokens, targets, docs, kv, activation)
        for a, e in zip([*states, logits, loss], [*hidden, want, ref_loss], strict=True):
            torch.testing.assert_close(a.double(), e, atol=3e-6, rtol=2e-5)
        loss.backward()
        ref_loss.backward()
        for name, param in params.items():
            torch.testing.assert_close(param.grad.double(), p[name].grad, atol=1e-6, rtol=2e-5)
        grad = flat(v.grad for v in params.values())
        expected_grad = flat(v.grad for v in p.values())
        before, ref_before = flat(params.values()), flat(p.values())
        opt.step()
        with torch.no_grad():
            for name, value in p.items():
                momentum[name].mul_(0.8).add_(value.grad)
                value.add_(momentum[name], alpha=-lr)
                value.grad = None
        update, expected = flat(params.values()) - before, flat(p.values()) - ref_before
        change, ref_change = flat(params.values()) - initial, flat(p.values()) - initial
        actual_state = flat(opt.state[v]["momentum_buffer"] for v in params.values())
        torch.testing.assert_close(actual_state, flat(momentum.values()), atol=1e-6, rtol=2e-5)
        for a, e in [(update, expected), (change, ref_change)]:
            assert torch.isfinite(a).all() and a.norm() > 0
            torch.testing.assert_close(a, e, atol=5e-7, rtol=2e-5)
            assert errors(a, e)[1] < 2e-4
        rows.append(dict(step=step+1, loss=loss.item(), ref_loss=ref_loss.item(), logits=errors(logits, want),
                         grad=errors(grad, expected_grad), grad_norm=grad.norm().item(),
                         update=errors(update, expected), update_norm=update.norm().item(),
                         cumulative=errors(change, ref_change), state=errors(actual_state, flat(momentum.values()))))
    return rows


CASES = [(2, "swiglu", False, False), (2, "swiglu", True, True),
         (1, "relu2", True, True), (4, "swiglu", False, True)]


@pytest.mark.parametrize(("kv", "activation", "packed", "nonzero"), CASES)
def test_decoder_fp64(kv, activation, packed, nonzero):
    with torch.random.fork_rng(devices=[]):
        rows = compare(kv, activation, packed, nonzero)
    print(json.dumps({"case": [kv, activation, packed, nonzero], "steps": rows}))
