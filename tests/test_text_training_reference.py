"""Independent FP64 reference for the native dense training objective."""

from copy import deepcopy
import json

import pytest
import torch
from torch.nn import functional as F

from nanochat.gpt import GPT, GPTConfig


def _rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


def _native_logits(model, tokens, documents, *, dtype=torch.float64, quantize=False):
    config = model.config
    batch, length = tokens.shape
    head_dim = config.n_embd // config.n_head
    position = torch.arange(length, dtype=dtype, device=tokens.device)
    starts = torch.cat((torch.ones_like(documents[:, :1], dtype=torch.bool),
                        documents[:, 1:] != documents[:, :-1]), dim=1)
    segments = starts.cumsum(dim=1)
    visible = (segments[:, :, None] == segments[:, None, :]) & (position[:, None] >= position)
    channels = torch.arange(0, head_dim, 2, dtype=dtype, device=tokens.device)
    phase = position[:, None] * 100_000 ** (-channels / head_dim)

    def operand(x):
        x = x.to(dtype)
        if quantize:
            # Round the operand's value. Keep the reference's backward math in FP32.
            return x + (x.detach().bfloat16().float() - x.detach())
        return x

    def linear(x, weight):
        return operand(x) @ operand(weight).T

    def rotate(x):
        a, b = operand(x).chunk(2, dim=-1)
        c, s = operand(phase.cos())[None, :, None, :], operand(phase.sin())[None, :, None, :]
        return torch.cat((a * c - b * s, b * c + a * s), dim=-1)

    w = dict(model.named_parameters())
    native = config.text_profile == "native"
    embedded = _rms(operand(w["transformer.wte.weight"][tokens]))
    x0 = embedded
    if native:
        smear = operand(w["smear_lambda"]) * linear(embedded[:, 1:, :24], w["smear_gate.weight"]).sigmoid()
        x0 = torch.cat((embedded[:, :1], embedded[:, 1:] + smear * embedded[:, :-1] * (~starts[:, 1:, None])), 1)
    x = x0
    backout = None
    for layer in range(config.n_layer):
        prefix = f"transformer.h.{layer}"
        if native:
            x = operand(w["resid_lambdas"][layer]) * x + operand(w["x0_lambdas"][layer]) * x0
        norm = _rms(x)
        q, k, v = (linear(norm, w[f"{prefix}.attn.c_{name}.weight"]).reshape(batch, length, heads, head_dim)
                   for name, heads in (("q", config.n_head), ("k", config.n_kv_head), ("v", config.n_kv_head)))
        q, k = (_rms(operand(rotate(value))) * 1.2 for value in (q, k))
        ratio = config.n_head // config.n_kv_head
        k, v = k.repeat_interleave(ratio, dim=2), v.repeat_interleave(ratio, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", operand(q), operand(k)) / head_dim**0.5
        weights = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
        att = torch.einsum("bhts,bshd->bthd", weights, operand(v)).reshape(batch, length, -1)
        x = x + linear(att, w[f"{prefix}.attn.c_proj.weight"])
        norm = _rms(x)
        gate = linear(norm, w[f"{prefix}.mlp.c_gate.weight"])
        value = linear(norm, w[f"{prefix}.mlp.c_fc.weight"])
        x = x + linear(F.silu(operand(gate)) * operand(value), w[f"{prefix}.mlp.c_proj.weight"])
        if layer == (config.n_layer - 1) // 2:
            backout = x
    if native:
        x = x - operand(w["backout_lambda"]) * backout
    logits = linear(_rms(x), w["lm_head.weight"][:config.vocab_size])
    if quantize:
        logits = operand(logits)
    return 15 * (logits / 15).tanh()


def test_native_gqa_logits_loss_gradients_and_update_against_fp64(record_property):
    with torch.random.fork_rng():
        torch.manual_seed(342)
        config = GPTConfig(n_layer=2, n_head=2, n_kv_head=1, n_embd=64, vocab_size=35,
                           sequence_len=8, window_pattern="L", ffn_hidden_dim=96, ffn_activation="swiglu",
                           embedding_precision="C", compute_dtype="float32",
                           smear=True, backout=True, residual_lambda=True)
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


def _packed_trajectory_inputs(phase, device):
    if phase == "base":
        stream = torch.arange(27, device=device).view(3, 9)
        docs = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2, 2], [3] * 9,
                             [4, 4, 5, 5, 5, 6, 6, 7, 7]], device=device)
        targets = stream[:, 1:].masked_fill(docs[:, :-1] != docs[:, 1:], -1)
        return stream[:, :-1], targets, docs[:, :-1]

    from scripts.chat_sft_core import ConversationPacker

    examples = [([0, 1, 2, 3, 4], [0, 0, 0, 1, 1]), ([0, 5, 6, 7, 8, 9], [0, 0, 0, 1, 1, 1]),
                ([0, 10, 11, 12], [0, 0, 0, 1]), ([0, 13, 14, 15], [0, 0, 0, 1])]
    packer = ConversationPacker(examples, lambda example: example, 0, 9, 3, vocab_size=64)
    packed = next(packer)
    rows, masks, docs = (torch.tensor(value, device=device)
                        for value in (packed.rows, packed.masks, packed.document_ids))
    targets = rows[:, 1:].masked_fill(~masks[:, 1:].bool(), -1)
    assert targets[targets.ne(-1)].sort().values.tolist() == [3, 4, 7, 8, 9, 12, 15]
    assert (docs[:, 1:] == -1).any() and targets[docs[:, 1:] == -1].eq(-1).all()
    return rows[:, :-1], targets, docs[:, :-1]


def _trajectory_update(model, optimizer, batch, lane, phase):
    params = list(model.parameters())
    optimizer.zero_grad(set_to_none=True)
    inputs, targets, documents = batch
    num_targets = targets.ne(-1).sum()
    logits, losses = [], []
    for x, y, docs in zip(inputs.split((1, 2)), targets.split((1, 2)), documents.split((1, 2)), strict=True):
        keep = y.ne(-1)
        if lane == "C":
            options = {"sparse_lm_head_capacity": 7} if phase == "sft" else {}
            with torch.no_grad():
                scores = model(x, document_ids=docs)
                all_losses = model(x, y, document_ids=docs, loss_reduction="none").view_as(y)
                assert all_losses[~keep].eq(0).all()
            loss = model(x, y, document_ids=docs, loss_reduction="sum", **options)
        else:
            scores = _native_logits(model, x, docs, dtype=torch.float32, quantize=lane == "B")
            active = scores[keep]
            loss = (active.logsumexp(-1) - active.gather(1, y[keep].unsqueeze(1)).squeeze(1)).sum()
        (loss / num_targets).backward()
        logits.append(scores.detach())
        losses.append(loss.detach())
    before = torch.cat([p.detach().flatten() for p in params])
    gradients = torch.cat([p.grad.detach().flatten() for p in params])
    grad_dtypes = sorted({str(p.grad.dtype) for p in params})
    optimizer.step()
    weights = torch.cat([p.detach().flatten() for p in params])
    table = model.transformer.wte.weight
    return {"loss": sum(losses) / num_targets, "logits": torch.cat(logits), "gradients": gradients,
            "grad_norm": gradients.norm(), "delta": weights - before, "weights": weights,
            "initial_weights": before,
            "adam_variance": optimizer.state[table]["exp_avg_sq"].detach().clone(),
            "optimizer_state": torch.cat([value.detach().float().flatten() for fields in optimizer.state.values()
                                         for value in fields.values() if torch.is_tensor(value)]),
            "grad_dtypes": grad_dtypes, "clip_coefficient": optimizer.last_step_stats["clip_coefficient"]}


def _trajectory_error(actual, reference):
    actual, reference = actual.detach().double().flatten(), reference.detach().double().flatten()
    difference = (actual - reference).abs()
    norm = float(reference.norm())
    relative = float(difference.norm() / norm) if norm else (0.0 if not difference.any() else None)
    cosine = float(F.cosine_similarity(actual, reference, dim=0)) if norm and actual.norm() else None
    return {"max_abs": float(difference.max()), "mean_abs": float(difference.mean()), "relative_l2": relative,
            "cosine": cosine, "nan": int(actual.isnan().sum()), "inf": int(actual.isinf().sum())}


def _first_update_attribution(model, optimizer, left, right):
    slices = {}
    offset = 0
    for name, parameter in model.named_parameters():
        end = offset + parameter.numel()
        slices[parameter] = name, slice(offset, end)
        offset = end
    total = float((right["delta"] - left["delta"]).double().square().sum())
    attribution = {}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            name, region = slices[parameter]
            delta_left, delta_right = (row["delta"][region].double() for row in (left, right))
            error_squared = (delta_left - delta_right).square()
            row = {"kind": group["kind"], "update_difference_fraction": float(error_squared.sum()) / total if total else 0.0}
            if group["kind"] == "adamw":
                eps = group["eps"]
                grad_left, grad_right = (lane["gradients"][region].double() * lane["clip_coefficient"]
                                         for lane in (left, right))
                vulnerable = (grad_left.sign() != grad_right.sign()) | (
                    torch.minimum(grad_left.abs(), grad_right.abs()) <= (grad_left - grad_right).abs() + eps)
                expected_deltas = []
                for lane, grad in ((left, grad_left), (right, grad_right)):
                    initial = lane["initial_weights"][region]
                    after = initial.double() * (1 - group["lr"] * group["weight_decay"])
                    after -= group["lr"] * grad / (grad.abs() + eps)
                    expected_deltas.append(after.float().double() - initial.double())
                row.update({"vulnerable_coordinates": int(vulnerable.sum()),
                            "vulnerable_update_difference_fraction": float(error_squared[vulnerable].sum()) / total if total else 0.0,
                            "formula_max_abs_left": float((delta_left - expected_deltas[0]).abs().max()),
                            "formula_max_abs_right": float((delta_right - expected_deltas[1]).abs().max())})
            attribution[name] = row
    return attribution


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="CUDA BF16 required")
@pytest.mark.parametrize(("phase", "kv_heads"), [("base", 2), ("sft", 2), ("sft", 1)])
def test_bf16_three_way_packed_trajectory(phase, kv_heads, tmp_path, record_property):
    from scripts.chat_sft_core import set_bf16_sft_adamw_epsilon

    # The first-update limits for logits, gradients, delta and Adam variance come
    # from test_optimizer_numeric_audit. Loss and norm use the same 2% scale as
    # their source logits and gradients. Later independent trajectories measure drift.
    bounds = {"loss": .02, "logits": .02, "gradients": .02, "grad_norm": .02,
              "delta": .075, "adam_variance": .05}
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(342)
        config = dict(n_layer=2, n_head=2, n_kv_head=kv_heads, n_embd=64, sequence_len=8, vocab_size=64,
                      text_profile="plain", window_pattern="L", ffn_hidden_dim=96, ffn_activation="swiglu",
                      embedding_precision="C")
        template = GPT(GPTConfig(**config, compute_dtype="float32"), pad_vocab_size_to=1).cuda()
        template.init_weights()
        for block in template.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=.025)
            torch.nn.init.normal_(block.mlp.c_proj.weight, std=.025)
        models = {lane: (GPT(GPTConfig(**config, compute_dtype="bfloat16"), pad_vocab_size_to=1).cuda()
                         if lane == "C" else deepcopy(template)) for lane in ("A", "B", "C")}
        models["C"].init_weights()
        for model in models.values():
            model.load_state_dict(template.state_dict())
            model.configure_attention_backend("cuda", "sdpa")
            model.fused_softcap_ce = False

    def make_optimizer(model):
        optimizer = model.setup_optimizer(embedding_lr=.01, matrix_lr=.002)
        if phase == "sft":
            # A and B evaluate the same SFT optimizer policy in reference precision.
            set_bf16_sft_adamw_epsilon(optimizer)
        optimizer.set_gradient_policy(.05)
        return optimizer

    optimizers = {lane: make_optimizer(model) for lane, model in models.items()}
    batch = _packed_trajectory_inputs(phase, "cuda")
    metrics, assertions = [], []
    replay_model = replay_optimizer = None
    for step in range(1, 5):
        inputs, targets, documents = batch
        inputs = (inputs + step - 1).remainder(64)
        targets = torch.where(targets.ne(-1), (targets + step - 1).remainder(64), targets)
        current_batch = inputs, targets, documents
        results = {lane: _trajectory_update(model, optimizers[lane], current_batch, lane, phase)
                   for lane, model in models.items()}
        actual = results["C"]
        assert models["C"].compute_dtype == torch.bfloat16 and actual["grad_dtypes"] == ["torch.float32"]
        assert 0 < actual["clip_coefficient"] < 1 and actual["delta"].count_nonzero()
        comparisons = {f"{right}_vs_{left}": {key: _trajectory_error(results[right][key], results[left][key])
                                               for key in (*bounds, "optimizer_state", "weights")}
                       for left, right in (("A", "B"), ("B", "C"), ("A", "C"))}
        metrics.append({"step": step, "comparisons": comparisons, "gradient_dtypes": actual["grad_dtypes"],
                        "valid_targets": int(targets.ne(-1).sum()), "clip": actual["clip_coefficient"]})
        if step == 1:
            metrics[-1]["first_update_attribution"] = {
                f"{right}_vs_{left}": _first_update_attribution(models[left], optimizers[left], results[left], results[right])
                for left, right in (("A", "B"), ("B", "C"), ("A", "C"))
            }
        for comparison, fields in comparisons.items():
            for key, error in fields.items():
                assertions.append((not error["nan"] and not error["inf"], step, comparison, key, error))
                if step == 1 and key in bounds:
                    relative = error["relative_l2"]
                    assertions.append((relative is not None and relative < bounds[key], step, comparison, key, error))
        if step == 2:
            path = tmp_path / "trajectory.pt"
            torch.save({"model": models["C"].state_dict(), "optimizer": optimizers["C"].state_dict()}, path)
            saved = torch.load(path, weights_only=True)
            replay_model = deepcopy(models["C"])
            replay_model.load_state_dict(saved["model"])
            replay_optimizer = make_optimizer(replay_model)
            replay_optimizer.load_state_dict(saved["optimizer"], require_initialized=True)
        elif step > 2:
            replay = _trajectory_update(replay_model, replay_optimizer, current_batch, "C", phase)
            for key in ("loss", "logits", "gradients", "grad_norm", "delta", "weights", "optimizer_state"):
                torch.testing.assert_close(replay[key], actual[key], rtol=0, atol=0)
    report = json.dumps({"phase": phase, "query_heads": 2, "kv_heads": kv_heads, "bounds": bounds,
                         "steps": metrics, "replayed_steps": [3, 4]}, allow_nan=False)
    record_property("bf16_three_way", report)
    print(report)
    assert all(row[0] for row in assertions), [row[1:] for row in assertions if not row[0]]
