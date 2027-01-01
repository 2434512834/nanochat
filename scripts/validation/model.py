"""Small, real nanochat models. All probes run in the validation worker."""
from __future__ import annotations

import math

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.ffn import get_ffn_activation, swiglu
from nanochat.gpt import GPT, GPTConfig, _supervised_cross_entropy, norm
from nanochat.model_config import validate_model_config
from nanochat.optim import MuonAdamW, NonFiniteGradientError
from nanochat.training_routes.decay import experimental_lr_multiplier


DTYPES = {"fp32": "float32", "bf16": "bfloat16"}
TOL = {"fp32": 1e-6, "bf16": 1e-2}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def rejects(operation, exception=ValueError):
    try:
        operation()
    except exception as error:
        return str(error)
    raise AssertionError(f"Expected {exception.__name__} before any mutation")


def compare(actual, expected, tolerance, label, *, rtol=None):
    """Use FP64 for diagnostics, never accept non-finite or broadcast comparisons."""
    a, b = actual.detach().double(), expected.detach().double()
    require(a.shape == b.shape and a.numel(), f"{label}: {a.shape} vs {b.shape}")
    require(torch.isfinite(a).all() and torch.isfinite(b).all(), f"{label}: NaN or Inf")
    diff = (a - b).abs()
    eps = torch.finfo(torch.float64).eps
    errors = {
        "max_abs": diff.max().item(),
        "max_rel": (diff / b.abs().clamp_min(eps)).max().item(),
        "relative_l2": (diff.norm() / b.norm().clamp_min(eps)).item(),
    }
    torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance if rtol is None else rtol,
                               msg=lambda msg: f"{label} {errors}\n{msg}")
    return errors


def config(ctx, **options):
    defaults = dict(sequence_len=64, vocab_size=128, n_embd=64, n_layer=2, n_head=4,
                    n_kv_head=4, compute_dtype=DTYPES[ctx.dtype])
    return GPTConfig(**(defaults | options))


def tiny_model(ctx, **options):
    torch.manual_seed(ctx.seed)
    model = GPT(config(ctx, **options)).to(ctx.device)
    model.init_weights()
    model.configure_attention_backend(ctx.device, "sdpa")
    return model


@torch.no_grad()
def activate_paths(model):
    # The native initializer intentionally masks attention and FFN outputs.
    for block in model.transformer.h:
        block.attn.c_proj.weight.normal_(std=.025)
        for layer in block.mlp.modules():
            if hasattr(layer, "c_proj"):
                layer.c_proj.weight.normal_(std=.025)
    model.smear_lambda.fill_(.5)


ARCHITECTURES = {
    "dense_mha": {},
    "gqa": dict(n_kv_head=2),
    "mla": dict(use_mla=True),
    "gdn": dict(attention_variant="gdn"),
    "dsa": dict(dsa_top_k=4),
    "local_global": dict(window_pattern="SL", short_window=4),
    "moe": dict(experts=3, expert_top_k=2),
    "swiglu": dict(ffn_activation="swiglu"),
    "residual": dict(residual_span=2, gated_residual=True),
    "high_base": dict(position={"base": 1_000_000}),
    "partial": dict(position={"partial_rotary_factor": .5}),
    "hprope": dict(position={"mode": "hprope"}),
    "attention_gate": dict(attention_output_gate=True, n_kv_head=2),
    "mtp": dict(mtp_attention=True),
    "conditional": dict(conditional_embedding=True),
}
FORMAL = {
    "gdn_qsa": dict(n_layer=4, qsa_budget=4),
    "kda_dsa": dict(n_layer=4, attention_variant="kda+dsa", sparse_budget=4),
    "kda_mla": dict(n_layer=4, attention_variant="kda+gated-mla"),
    "gdp_sparse_mqa": dict(n_layer=4, attention_variant="gdp+sparse-mqa", sparse_budget=4),
    "gated_dsa": dict(attention_variant="gated-dsa+indexcache", sparse_budget=4),
    "csa2": dict(n_layer=3, attention_variant="csa2", sparse_budget=4),
    "gdp": dict(attention_variant="gdp"),
}
UNSUPPORTED = {
    "bad_grouping": dict(n_kv_head=3),
    "mla_gqa": dict(use_mla=True, n_kv_head=2),
    "mla_dsa": dict(use_mla=True, dsa_top_k=4),
    "gdn_gqa": dict(attention_variant="gdn", n_kv_head=2),
    "dsa_gqa": dict(dsa_top_k=4, n_kv_head=2),
    "qsa_shallow": dict(qsa_budget=4),
    "qsa_mla": dict(n_layer=4, qsa_budget=4, use_mla=True),
    "gate_moe": dict(attention_output_gate=True, experts=2),
    "invalid_router": dict(experts=2, expert_top_k=2),
    "partial_mtp": dict(position={"partial_rotary_factor": .5}, mtp_attention=True),
    "odd_rotary_width": dict(position={"partial_rotary_factor": 3 / 16}),
}

# Keep the oracle independent of nanochat.attention.attention_class. A silent
# switch to dense attention would still give finite gradients and good shapes.
_LAYERS = {
    "mla": ["MultiHeadLatentAttention"] * 2,
    "dsa": ["DeepSeekSparseAttention"] * 2,
    "gdn": ["GatedDeltaNet"] * 2,
    "attention_gate": ["GatedSelfAttention"] * 2,
    "gdn_qsa": ["GatedDeltaNet"] * 3 + ["QwenSparseAttention"],
    "kda_dsa": ["KimiDeltaAttention"] * 3 + ["GatedDSA"],
    "kda_mla": ["KimiDeltaAttention"] * 3 + ["GatedMLA"],
    "gdp_sparse_mqa": ["GatedDeltaProduct"] * 3 + ["SparseMQA"],
    "gated_dsa": ["GatedDSA"] * 2,
    "csa2": ["CompressedSparseAttention"] * 3,
    "gdp": ["GatedDeltaProduct"] * 2,
}


def _dense_projection(model, angles):
    """Compare real projected Q/K to positive-angle RoPE with an unrotated suffix."""
    cfg = model.config
    attn = model.transformer.h[0].attn
    width, pairs = cfg.attention_head_dim, angles.size(1)
    x = torch.randn(1, angles.size(0), cfg.n_embd, device=angles.device)
    q, k, _ = attn.project(x, (model.cos[:, :x.size(1)], model.sin[:, :x.size(1)]))
    phase = torch.polar(torch.ones_like(angles), angles)[None, :, None, :]
    for projected, linear, heads in ((q, attn.c_q, cfg.n_head), (k, attn.c_k, cfg.n_kv_head)):
        raw = (x.double() @ linear.weight.double().T).reshape(1, x.size(1), heads, width)
        vector = torch.complex(raw[..., :pairs], raw[..., pairs:2 * pairs]) * phase
        rotated = torch.cat((vector.real, vector.imag, raw[..., 2 * pairs:]), dim=-1)
        expected = 1.2 * rotated / (rotated.square().mean(-1, keepdim=True) + 1e-6).sqrt()
        compare(projected, expected, 2e-6, "Q/K rotary projection", rtol=1e-6)


@torch.no_grad()
def _check_initial(model, ctx, name):
    cfg = model.config
    require(all(torch.isfinite(p).all() for p in model.parameters()), "invalid initialization")
    layers = [type(block.attn).__name__ for block in model.transformer.h]
    require(layers == _LAYERS.get(name, ["CausalSelfAttention"] * cfg.n_layer),
            f"{name}: unexpected attention layout {layers}")
    counts = model.num_scaling_params()
    require(counts["total"] == sum(p.numel() for p in model.parameters()), "parameter count")
    require(counts["lm_head"] == cfg.n_embd * cfg.vocab_size and
            counts["wte"] == cfg.n_embd * (cfg.vocab_size + 4 * cfg.conditional_embedding),
            "embedding or LM head count")
    for layer in (model.transformer.wte, model.lm_head):
        require(layer.weight.shape == (cfg.vocab_size, cfg.n_embd) and layer.weight.std() > 0,
                "empty vocabulary projection")
    for block in model.transformer.h:
        require(not block.attn.c_proj.weight.count_nonzero(), "nonzero initial attention projection")
    if cfg.attention_output_gate:
        require(not model.transformer.h[0].attn.output_gate.weight.count_nonzero(), "gate initialization")
    if cfg.conditional_embedding:
        require(not model.control_embedding.count_nonzero(), "non-neutral initial control")
    # Independent frequencies, including the partial-width exponent.
    base = cfg.position.base if cfg.position else 100_000
    width = int(cfg.attention_head_dim * (cfg.position.partial_rotary_factor if cfg.position else 1))
    pair = torch.arange(width // 2, device=ctx.device, dtype=torch.float64)
    angles = torch.outer(torch.arange(16, device=ctx.device, dtype=pair.dtype), base ** (-2 * pair / width))
    for table, expected in ((model.cos, angles.cos()), (model.sin, angles.sin())):
        compare(table[0, :16, 0], expected, TOL[ctx.dtype], "rotary table")
    if name in ("dense_mha", "gqa", "high_base", "partial", "hprope"):
        d = cfg.n_embd
        attn_rows = 2 * (cfg.n_head + cfg.n_kv_head) * cfg.attention_head_dim
        ffn_matrices = 3 if get_ffn_activation(cfg.ffn_activation).gated else 2
        expected = (attn_rows + ffn_matrices * cfg.ffn_hidden_dim) * d * cfg.n_layer
        require(counts["transformer_matrices"] == expected, "incorrect MHA/GQA parameter dimensions")
        if ctx.dtype == "fp32":
            _dense_projection(model, angles)
    return counts


@torch.no_grad()
def _isolation(model, tokens, tol):
    model.eval()
    logits = model(tokens)
    require(logits.shape == (*tokens.shape, model.config.vocab_size) and torch.isfinite(logits).all(),
            "invalid logits")
    compare(model(tokens[:, :1]), logits[:, :1], tol, "length one")
    compare(model(tokens[:1]), logits[:1], tol, "batch independence")
    altered = tokens.clone()
    altered[:, 32:] = 0
    compare(model(altered)[:, :32], logits[:, :32], tol, "causality")
    # Padding is an isolated document with ID -1. Include left and right padding.
    docs = torch.full_like(tokens, -1)
    docs[:, 3:23], docs[:, 23:60] = 0, 1
    packed = dict(document_ids=docs)
    baseline = model(tokens, **packed)
    altered = tokens.clone()
    altered[docs != 1] = model.config.vocab_size - 1
    compare(model(altered, **packed)[:, 23:60], baseline[:, 23:60], tol, "packed leakage")
    compare(model(tokens[:, 23:60]), baseline[:, 23:60], tol, "local document positions")
    rejects(lambda: model(tokens[:, :0]))
    rejects(lambda: model(tokens, document_ids=docs[:, :-1]))


def _architecture_case(ctx, name, opts):
    model = tiny_model(ctx, **opts)
    counts = _check_initial(model, ctx, name)
    tokens = torch.randint(1, 128, (2, 64), device=ctx.device)
    if name == "dense_mha":
        rejects(lambda: model(tokens, control_level=1))
        # A disabled extension must accept the same state dict and preserve logits.
        off = tiny_model(ctx, conditional_embedding=False, attention_output_gate=False,
                         experts=0, mtp_attention=False)
        off.load_state_dict(model.state_dict(), strict=True)
        compare(off(tokens), model(tokens), 0., "optional modules disabled")
        off.enable_conditional_embedding()
        compare(off(tokens, control_level=0), model(tokens), 0., "neutral control")
    activate_paths(model)
    _isolation(model, tokens, TOL[ctx.dtype])
    model.train()
    labels = tokens.roll(-1, dims=1)
    labels[:, -1] = -1
    options = {}
    if name == "mtp":
        options.update(mtp_depth=1, mtp_bos=0)
    if name == "conditional":
        options.update(control_level=torch.arange(64, device=ctx.device).expand_as(tokens) % 4)
    optimizer = mixed_optimizer(model, lr=.001, weight_decay=0)
    tracked = {"lm_head": model.lm_head.weight, "embedding": model.transformer.wte.weight}
    for idx, block in enumerate(model.transformer.h):
        tracked[f"attn_{idx}"] = block.attn.c_proj.weight
    if name == "mtp":
        tracked["mtp"] = model.mtp_layer.output.weight
    if name == "conditional":
        tracked["control"] = model.control_embedding
    if name == "attention_gate":
        tracked["gate"] = model.transformer.h[0].attn.output_gate.weight
    if name == "swiglu":
        tracked["swiglu"] = model.transformer.h[0].mlp.c_gate.weight
    if name == "moe":
        tracked["expert"] = model.transformer.h[0].mlp.experts[0].c_proj.weight
    before = {key: p.detach().clone() for key, p in tracked.items()}
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = model(tokens, labels, loss_reduction="sum", **options) / labels.ne(-1).sum()
        require(torch.isfinite(loss), f"{name}: invalid loss")
        losses.append(loss.item())
        loss.backward()
        for key, param in model.named_parameters():
            if param.grad is not None:
                require(torch.isfinite(param.grad).all(), f"{name}: nonfinite gradient {key}")
        for key, param in tracked.items():
            require(param.grad is not None and param.grad.count_nonzero(), f"{name}: no gradient {key}")
        optimizer.step()
        require(all(torch.isfinite(p).all() for p in model.parameters()), f"{name}: invalid update")
    deltas = {key: (p.detach().double() - before[key]).norm().item() for key, p in tracked.items()}
    require(all(deltas.values()), f"{name}: zero update {deltas}")
    return dict(status="PASS", parameters=counts, losses=losses, update_l2=deltas,
                attention=[type(block.attn).__name__ for block in model.transformer.h])


def architecture(ctx):
    cases = ARCHITECTURES | (FORMAL if ctx.formal else {})
    rows = {}
    for name, opts in cases.items():
        try:
            rows[name] = _architecture_case(ctx, name, opts)
        except (AssertionError, ValueError, RuntimeError) as error:
            rows[name] = dict(status="FAIL", reason=str(error))
    refused = {name: rejects(lambda: validate_model_config(config(ctx, **opts)))
               for name, opts in UNSUPPORTED.items()}
    failures = [name for name in rows if rows[name]["status"] != "PASS"]
    return dict(status="FAIL" if failures else "PASS", reason=", ".join(failures),
                metrics=dict(architectures=len(rows), failed=len(failures), rejected=len(refused)),
                cases=rows, rejected=refused, formal_only=sorted(set(FORMAL) - rows.keys()))


def _loss_reference(logits, labels):
    mask = labels.ne(-1)
    z = logits[mask].double()
    if not z.numel():
        return z.sum()
    target = z.gather(1, labels[mask].unsqueeze(1)).squeeze(1)
    return (z.logsumexp(1) - target).mean()


def _accumulation(ctx):
    model = tiny_model(ctx, n_kv_head=2)
    activate_paths(model)
    tokens = torch.randint(128, (3, 64), device=ctx.device)
    labels = tokens.roll(-1, 1)
    labels[0, 1:], labels[1, 23:], labels[2, :] = -1, -1, -1
    count = labels.ne(-1).sum()
    require(count == 24, "incorrect supervised denominator")
    objective = model(tokens, labels)
    objective.backward()

    def gradients():
        rows = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                require(param.grad is not None, f"missing gradient {name}")
                rows.append(param.grad.detach().float().flatten())
        return torch.cat(rows)

    baseline = gradients()
    model.zero_grad(set_to_none=True)
    sums = []
    for x, y in zip(tokens.split(1), labels.split(1), strict=True):
        loss = model(x, y, loss_reduction="sum") / count
        sums.append(loss.item())
        loss.backward()
    require(sums[-1] == 0., "empty microbatch has loss")
    errors = compare(gradients(), baseline, TOL[ctx.dtype], "global token accumulation")
    require(baseline.norm() > 0, "vanishing gradients")
    delta = abs(sum(sums) - objective.item())
    require(delta <= TOL[ctx.dtype], f"accumulation loss error {delta}")
    model.zero_grad(set_to_none=True)
    empty = model(tokens, torch.full_like(labels, -1))
    empty.backward()
    require(empty == 0 and not gradients().count_nonzero(), "empty supervision updated gradients")
    return dict(gradient=errors, loss_difference=delta, norm=baseline.double().norm().item(),
                supervised_tokens=count.item(), zero_fraction=baseline.eq(0).double().mean().item())


def _optimizer(device):
    # A fixed analytic gradient separates optimizer errors from loss/forward noise.
    param = torch.nn.Parameter(torch.tensor([1., -2., .5], device=device))
    optimizer = MuonAdamW([dict(kind="adamw", params=[param], lr=.01, weight_decay=.1,
                                betas=(.9, .95), eps=1e-8)])
    optimizer.set_gradient_policy(1.)
    start = param.detach().double()
    for bad in (math.nan, math.inf, -math.inf, 1e30):
        param.grad = torch.full_like(param, bad)
        rejects(optimizer.step, NonFiniteGradientError)
        require(not optimizer.state and torch.equal(param.double(), start), "nonfinite step mutated state")
    rates = [experimental_lr_multiplier(i, 4, 2, .5, .1, "linear") for i in range(4)]
    require(rates == [.5, 1., .55, .1], f"bad LR schedule {rates}")
    reference = torch.nn.Parameter(start.clone())
    oracle = torch.optim.AdamW([reference], lr=.01, betas=(.9, .95), weight_decay=.1,
                               eps=1e-8, foreach=False)
    for i, multiplier in enumerate(rates):
        param.grad = torch.tensor([3., 4., 0.], device=device) * (-1) ** i
        reference.grad = param.grad.double() / 5.
        for opt in (optimizer, oracle):
            opt.param_groups[0]["lr"] = .01 * multiplier
            opt.step()
        stats = optimizer.last_step_stats
        require(stats["global_grad_norm"] == 5. and stats["clip_coefficient"] == .2,
                f"unexpected clipping {stats}")
        for key in ("exp_avg", "exp_avg_sq"):
            compare(optimizer.state[param][key], oracle.state[reference][key], 1e-7, key)
        compare(param, reference, 1e-6, "AdamW parameter")
    require(not torch.equal(start, param.double()), "empty AdamW update")
    return dict(update=compare(param.double() - start, reference - start, 1e-6, "AdamW delta"),
                lr_multipliers=rates, clip=stats)


def numerics(ctx):
    torch.manual_seed(ctx.seed)
    dtype = getattr(torch, DTYPES[ctx.dtype])
    z = torch.tensor([[1e4, 0., -1e4], [0., 0., 0.], [1., -2., .5], [-1e4, 1e4, 0.]],
                     device=ctx.device, dtype=dtype).requires_grad_()
    y = torch.tensor([2, 0, -1, 1], device=ctx.device)
    truth = z.detach().double().requires_grad_()
    loss, ref = _supervised_cross_entropy(z, y, "mean"), _loss_reference(truth, y)
    loss.backward()
    ref.backward()
    tol = TOL[ctx.dtype]
    loss_error = compare(loss, ref, 1e-3, "large-logit loss", rtol=1e-7)
    derivative = compare(z.grad, truth.grad, tol, "CE derivative")
    require(not z.grad[2].count_nonzero(), "ignored label has gradient")
    x = torch.randn(4, 64, device=ctx.device, dtype=dtype)[:, ::2]
    rms_input = x * 1e-3
    normalized = rms_input.double() / (rms_input.double().square().mean(1, keepdim=True) + 1e-6).sqrt()
    rms = compare(norm(rms_input), normalized, tol, "RMSNorm")
    gate = compare(swiglu(x, x), x.double().square() * x.double().sigmoid(), tol, "SwiGLU")
    # Explicitly distinguish a saturated but nonzero FP64 derivative from a lost derivative.
    tail = torch.tensor([[0., -20.]], device=ctx.device, dtype=dtype, requires_grad=True)
    _supervised_cross_entropy(tail, y[1:2], "mean").backward()
    target = math.exp(-20) / (1 + math.exp(-20))
    tail_grad = tail.grad[0, 1].item()
    require(math.isclose(tail_grad, target, rel_tol=tol),
            f"unexpected underflow behavior {tail_grad}")
    accumulation = _accumulation(ctx)
    adam = _optimizer(ctx.device)
    return dict(status="PASS", metrics=dict(loss=loss.item(), loss_difference=loss_error["max_abs"],
                gradient_max_abs=derivative["max_abs"], parameter_update_max_abs=adam["update"]["max_abs"],
                gradient_norm=accumulation["norm"]), loss_error=loss_error, gradient=derivative,
                accumulation=accumulation, optimizer=adam, rms_norm=rms, swiglu=gate,
                tail_gradient=dict(reference=target, measured=tail_grad, underflow=tail_grad == 0))


def inference(ctx):
    from .model_inference import run
    return run(ctx)


def attention(ctx):
    from .model_attention import run
    return run(ctx)
