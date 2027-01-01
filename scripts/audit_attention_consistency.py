"""Paired CUDA attention diagnostics, with no production configuration changes."""
import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles.graph import GraphedTrainStep
from scripts.bench_kda_mha import normalize_accumulated_gradients, optimizer_for


def errors(expected, actual, atol, rtol, *, coordinates=False):
    if expected.shape != actual.shape:
        raise ValueError(f"Shape mismatch: {expected.shape} and {actual.shape}")
    a, b = expected.detach().double().reshape(-1), actual.detach().double().reshape(-1)
    if a.shape != b.shape or not a.numel():
        raise ValueError("Expected nonempty tensors with equal shapes")
    finite = a.isfinite() & b.isfinite()
    if not finite.all():
        failed = ~finite | ((a - b).abs() > atol + rtol * a.abs())
        row = dict(nonfinite=True, nonfinite_count=int((~finite).sum()), outside=int(failed.sum()), n=a.numel())
        if coordinates:
            row.update(shape=list(expected.shape), outside_flat_indices=failed.nonzero(as_tuple=True)[0].tolist())
        return row
    d = (a - b).abs()
    a_norm, b_norm = a.norm().item(), b.norm().item()
    close = d <= atol + rtol * a.abs()
    fractions = [.5, .95, .99, .999]
    if d.numel() <= 2**24:
        p50, p95, p99, p999 = d.quantile(d.new_tensor(fractions)).tolist()
    else:
        ordered = d.sort().values
        indices = d.new_tensor(fractions) * (d.numel() - 1)
        lower = indices.long()
        p50, p95, p99, p999 = torch.lerp(ordered[lower], ordered[indices.ceil().long()], indices - lower).tolist()
    row = dict(max_abs=d.max().item(), rel_l2=d.norm().item() / a_norm if a_norm else None,
               cosine=(a @ b).item() / (a_norm * b_norm) if a_norm and b_norm else None,
               sign_agreement=(a.sign() == b.sign()).double().mean().item(),
               p50=p50, p95=p95, p99=p99, p999=p999, mean_abs=d.mean().item(),
               outside=int((~close).sum()), outside_fraction=(~close).double().mean().item(), n=a.numel(),
               reference_near_zero=(a.abs() <= 1e-7).double().mean().item(),
               candidate_near_zero=(b.abs() <= 1e-7).double().mean().item())
    if coordinates and row["outside"]:
        ids = torch.topk(d.masked_fill(close, -1), min(12, row["outside"])).indices
        row["shape"] = list(expected.shape)
        row["outside_flat_indices"] = (~close).nonzero(as_tuple=True)[0].tolist()
        row["largest_outside"] = [dict(flat_index=i, reference=x, candidate=y)
                                  for i, x, y in zip(ids.tolist(), a[ids].tolist(), b[ids].tolist())]
        row["opposite_sign_outside"] = int(((a * b < 0) & ~close).sum())
    return row


def attention_reference():
    from flash_attn import flash_attn_func

    rng = torch.Generator(device="cuda").manual_seed(241)
    inputs = tuple(torch.randn((2, 65, 2, 64), device="cuda", generator=rng).bfloat16() for _ in range(3))
    dy = torch.randn(inputs[0].shape, device="cuda", generator=rng).bfloat16()
    evaluated = {}
    for mode, dtype in (("fp64_math", torch.float64), ("fp32_math", torch.float32),
                        ("bf16_math", torch.bfloat16), ("bf16_fa2", torch.bfloat16)):
        q, k, v = (x.to(dtype).detach().requires_grad_() for x in inputs)
        if mode == "bf16_fa2":
            out = flash_attn_func(q, k, v, causal=True)
        else:
            with sdpa_kernel(SDPBackend.MATH):
                out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                     v.transpose(1, 2), is_causal=True).transpose(1, 2)
        grads = torch.autograd.grad(out, (q, k, v), grad_outputs=dy.to(dtype))
        evaluated[mode] = (out, *grads)
    return {mode: {name: errors(a, b, .001, .05) for name, a, b in
                   zip(("attention", "q_grad", "k_grad", "v_grad"), evaluated["fp64_math"], values)}
            for mode, values in evaluated.items() if mode != "fp64_math"}


def kda_frontend():
    from fla.modules.causal_conv1d import causal_conv1d
    from fla.modules.norm.l2norm import l2norm

    model = make_model("kda", "scan", length=128, width=512, depth=1, dtype="bfloat16", stress=True)
    x, _ = next(batches(128, 319))
    attention = model.transformer.h[0].attn
    with torch.no_grad():
        normed = F.rms_norm(model.transformer.wte(x).bfloat16(), (512,), eps=1e-6)
        raw, taps, _, _ = attention.project_inputs(normed)
        taps = taps.bfloat16()
        frames = F.pad(raw, (0, 0, 3, 0)).unfold(1, 4, 1)
        scan_conv = F.silu((frames * taps).sum(-1))
        exact_conv = F.silu((frames.double() * taps.double()).sum(-1)).bfloat16()
        fla_conv, _ = causal_conv1d(raw, weight=taps, activation="silu")
        query = fla_conv[..., :512].view(1, 128, 8, 64)
    rng = torch.Generator(device="cuda").manual_seed(412)
    upstream = torch.randn(query.shape, device="cuda", generator=rng).bfloat16()
    result = dict(scan_vs_fla_conv=errors(scan_conv, fla_conv, .001, .05),
                  fp64_vs_fla_conv=errors(exact_conv, fla_conv, .001, .05),
                  fp64_vs_scan_conv=errors(exact_conv, scan_conv, .001, .05))
    for name, source in (("natural", query), ("near_zero", (query * 1e-4).bfloat16())):
        forward_backward = {}
        for mode in ("scan", "fla", "fp64_additive", "fp64_clamp"):
            value = source.detach().clone().requires_grad_(True)
            if mode == "fla":
                output = l2norm(value)
            elif mode == "scan":
                output = F.normalize(value.float(), dim=-1)
            else:
                precise = value.double()
                if mode == "fp64_additive":
                    output = precise * torch.rsqrt(precise.square().sum(-1, keepdim=True) + 1e-6)
                else:
                    output = F.normalize(precise, dim=-1)
            grad, = torch.autograd.grad(output, value, grad_outputs=upstream.to(output.dtype))
            forward_backward[mode] = output, grad
        result[name] = {
            f"{a}_vs_{b}": {phase: errors(x, y, .001, .05) for phase, x, y in
                            zip(("value", "grad"), forward_backward[a], forward_backward[b])}
            for a, b in (("scan", "fla"), ("fp64_additive", "fla"), ("fp64_clamp", "scan"),
                         ("fp64_additive", "fp64_clamp"))
        }
    return result


def make_model(arch, backend, *, length, width, depth, dtype, stress):
    torch.manual_seed(217)
    cfg = GPTConfig(sequence_len=length, vocab_size=320, n_layer=depth, n_embd=width,
                    n_head=width // 64, n_kv_head=width // 64, ffn_activation="swiglu",
                    ffn_hidden_dim=2 * width, window_pattern="L",
                    compute_dtype=dtype, embedding_precision="C",
                    attention_variant="kda" if arch == "kda" else None)
    model = GPT(cfg).cuda()
    model.init_weights()
    model.fused_softcap_ce = False
    requested = "fa2" if backend == "fa2" else "sdpa"
    if model.configure_attention_backend("cuda", requested) != requested:
        raise RuntimeError(f"Attention backend diverged from requested {requested}")
    for block in model.transformer.h:
        if arch == "kda":
            block.attn.full_sequence_backend = "fla" if backend == "fla" else None
            block.attn.parallel_stride = None
        if stress:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=.02)
    return model


def batches(length, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    for ignored in (7, 21):
        x = torch.randint(320, (1, length), device="cuda", generator=rng)
        y = torch.randint(320, x.shape, device="cuda", generator=rng)
        y[:, -ignored:] = -1
        yield x, y


def trace_modules(model, trace):
    handles = []

    def save(name, tensor):
        trace.setdefault(name + ".value", []).append(tensor.detach())
        if tensor.requires_grad:
            def save_grad(grad):
                trace.setdefault(name + ".grad", []).append(grad.detach())
            tensor.register_hook(save_grad)

    for name, mod in model.named_modules():
        if name.startswith("transformer.h.") or name in ("lm_head", "transformer.wte"):
            def observe(module, inputs, output, name=name):
                if isinstance(output, torch.Tensor):
                    save(name, output)
                if name.endswith("c_proj") or name == "lm_head":
                    save(name + ".input", inputs[0])
            handles.append(mod.register_forward_hook(observe))
    return handles


def compare_trees(left, right, atol, rtol, *, coordinates=False):
    if left.keys() != right.keys():
        raise ValueError(f"Different observation points: {left.keys() ^ right.keys()}")
    return {name: errors(t, right[name], atol, rtol, coordinates=coordinates) for name, t in left.items()}


def adamw_before(model, opt):
    named = dict(model.named_parameters())
    result = {}
    for name in ("transformer.wte.weight", "lm_head.weight"):
        param = named[name]
        group = next(g for g in opt.param_groups if any(p is param for p in g["params"]))
        assert group["kind"] == "adamw"
        state = opt.state[param]
        result[name] = dict(param=param, group=group, w=state.get("master_weight", param).detach().double(),
                            m=state.get("exp_avg", torch.zeros_like(param)).double(),
                            v=state.get("exp_avg_sq", torch.zeros_like(param)).double(),
                            grad=param.grad.detach().clone(), step=state.get("step", 0) + 1)
    return result


def reconstruct_adamw(opt, before, grads):
    result = {}
    actual_clip = opt.last_step_stats["clip_coefficient"]
    norm = math.sqrt(math.fsum(g.double().square().sum().item() for g in grads.values()))
    clip = min(1., opt.max_grad_norm / norm) if norm and opt.max_grad_norm is not None else 1.
    for name, item in before.items():
        p, group, step = item["param"], item["group"], item["step"]
        state = opt.state[p]
        g = item["grad"].double() * clip
        b1, b2 = group["betas"]
        lr, eps, decay = group["lr"], group["eps"], group["weight_decay"]
        m = b1 * item["m"] + (1 - b1) * g
        v = b2 * item["v"] + (1 - b2) * g.square()
        update = lr * (m / (1 - b1**step)) / ((v / (1 - b2**step)).sqrt() + eps)
        pred = item["w"] * (1 - lr * decay) - update
        result[name] = dict(step=step, lr=lr, epsilon=eps, weight_decay=decay, betas=[b1, b2],
                            clip=actual_clip, fp64_clip=clip, fp64_norm=norm,
                            update_norm=update.norm().item(), bias_correction=[1-b1**step, 1-b2**step],
                            first_moment=errors(m, state["exp_avg"], .001, .05),
                            second_moment=errors(v, state["exp_avg_sq"], .001, .05),
                            weight=errors(pred.to(p.dtype), p, 6e-4, 1e-5))
    return result


def run_arm(arch, backend, *, length, width, depth, dtype="bfloat16", steps=1, graph=False, stress=False):
    model = make_model(arch, backend, length=length, width=width, depth=depth, dtype=dtype, stress=stress)
    optimizer = optimizer_for(model, 2 * length)
    observed = {}
    handles = trace_modules(model, observed) if steps == 1 and not graph else []
    captured = GraphedTrainStep(model, {}, isolated_warmup=True, preserve_none=True) if graph else None
    if graph:
        model.require_graph = True
    audit = {}
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        checkpoint = step in (1, 2, 4, 20, 100)
        inputs = list(batches(length, 319 + step))
        valid = sum(int(y.ne(-1).sum()) for _, y in inputs)
        losses = []
        with sdpa_kernel(SDPBackend.MATH) if backend == "math" else nullcontext():
            for x, y in inputs:
                if graph:
                    loss = captured(x, y, 2 * length)
                else:
                    loss = model(x, y, loss_reduction="sum")
                    (loss / (2 * length)).backward()
                losses.append(loss.detach())
        normalize_accumulated_gradients(model, 2 * length, valid)
        if checkpoint:
            params_before = {n: p.detach().clone() for n, p in model.named_parameters()}
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            before = adamw_before(model, optimizer)
        optimizer.step()
        for handle in handles:
            handle.remove()
        if not checkpoint:
            continue
        if graph and (captured.replays != 2 * step or captured.fallbacks):
            raise RuntimeError("Graph run did not replay every requested microbatch")
        model.eval()
        with torch.no_grad(), sdpa_kernel(SDPBackend.MATH) if backend == "math" else nullcontext():
            x, y = next(batches(length, 813))
            val_loss = float(model(x, y, loss_reduction="mean"))
        model.train()
        recurrent = [getattr(layer.attn, "last_gdn_backend", None) for layer in model.transformer.h]
        if arch == "kda" and recurrent != [backend] * depth:
            raise RuntimeError(f"Expected {backend} on every KDA layer, got {recurrent}")
        weights = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        update_sq = sum(float((p.detach().double() - params_before[n].double()).square().sum())
                        for n, p in model.named_parameters())
        states = {f"{n}.{key}": value.detach().cpu().clone()
                  for n, p in model.named_parameters() for key, value in optimizer.state[p].items()
                  if isinstance(value, torch.Tensor)}
        all_finite = all(t.isfinite().all().item() for t in (*weights.values(), *states.values(), *grads.values()))
        audit[step] = dict(
            metrics=dict(loss=float(torch.stack(losses).sum() / valid), validation_loss=val_loss,
                         valid_targets=valid, grad_norm=optimizer.last_step_stats["global_grad_norm"],
                         update_norm=update_sq**.5, finite=all_finite,
                         backend=model.attention_backend,
                         recurrent=recurrent,
                         graph_replays=captured.replays if graph else 0,
                         adamw=reconstruct_adamw(optimizer, before, grads)),
            weights=weights, states=states, grads={n: g.cpu() for n, g in grads.items()},
            layers={name: torch.cat([t.flatten().cpu() for t in tensors]) for name, tensors in observed.items()},
            layer_shapes={name: [list(t.shape) for t in tensors] for name, tensors in observed.items()},
        )
    return audit


def paired(a, b):
    results = {}
    for step, left in a.items():
        right = b[step]
        if not (left["metrics"]["graph_replays"] or right["metrics"]["graph_replays"]):
            if left["layer_shapes"] != right["layer_shapes"]:
                raise ValueError("Different layer observations or per-microbatch tensor shapes")
        weights = compare_trees(left["weights"], right["weights"], 6e-4, 1e-5, coordinates=True)
        update_outlier_gradients = {}
        for name in ("transformer.wte.weight", "lm_head.weight"):
            if not weights[name]["outside"]:
                continue
            mask = ~torch.isclose(right["weights"][name].double(), left["weights"][name].double(),
                                  atol=6e-4, rtol=1e-5)
            a_grad, b_grad = (arm["grads"][name][mask].double() for arm in (left, right))
            update_outlier_gradients[name] = dict(
                reference_max_abs=a_grad.abs().max().item(), candidate_max_abs=b_grad.abs().max().item(),
                median_abs_reference=a_grad.abs().median().item(), median_abs_candidate=b_grad.abs().median().item(),
                gradient_sign_disagreement=int((a_grad.sign() != b_grad.sign()).sum()))
        results[step] = dict(reference=left["metrics"], candidate=right["metrics"], weights=weights,
                             update_outlier_gradients=update_outlier_gradients,
                             gradients=compare_trees(left["grads"], right["grads"], .001, .05, coordinates=True),
                             states=compare_trees(left["states"], right["states"], .001, .05),
                             layers={n: errors(t, right["layers"][n], .001 if n.endswith(".grad") else .03,
                                               .05 if n.endswith(".grad") else .02, coordinates=True)
                                        | dict(tensor_shapes=left["layer_shapes"][n])
                                     for n, t in left["layers"].items() if n in right["layers"]},
                             update_gate=not any(row["outside"] for row in weights.values()))
    return results


def paired_violations(results):
    violations = {}
    for step, result in results.items():
        outside = [f"{category}.{name}" for category in ("weights", "gradients", "states", "layers")
                   for name, row in result[category].items() if row["outside"]]
        if not (result["reference"]["finite"] and result["candidate"]["finite"]):
            outside.append("nonfinite_training")
        if outside:
            violations[step] = outside
    if not results:
        raise ValueError("A numerical gate must contain at least one compared update")
    return violations


def kda_normalization_candidate():
    import fla.ops.kda as kda

    original = kda.chunk_kda

    def clamped(q, k, v, g, beta, **options):
        # Match the Scan's normalization formula before the fused recurrence.
        if not options.pop("use_qk_l2norm_in_kernel"):
            raise RuntimeError("Expected FLA to normalize Q and K")
        q, k = (F.normalize(x.float(), dim=-1).to(x.dtype) for x in (q, k))
        return original(q, k, v, g, beta, use_qk_l2norm_in_kernel=False, **options)

    cfg = dict(length=128, width=512, depth=6, stress=True)
    scan = run_arm("kda", "scan", **cfg)
    existing = run_arm("kda", "fla", **cfg)
    with patch.object(kda, "chunk_kda", clamped):
        candidate = run_arm("kda", "fla", **cfg)
    return dict(existing=paired(scan, existing), clamped=paired(scan, candidate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("layers", "trajectory", "frontend", "kda-norm-candidate"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        def emit(row):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            emit(dict(status="NOT_RUN", reason="requires native CUDA BF16", exit_code=2))
            return 2
        failed = False

        def emit_pair(case, arch, results, **metadata):
            nonlocal failed
            violations = paired_violations(results)
            failed |= bool(violations)
            emit(dict(case=case, arch=arch, results=results, violations=violations,
                      status="FAIL" if violations else "PASS", **metadata))

        if args.mode == "frontend":
            emit(kda_frontend() | {"acceptance_status": "NOT_RUN", "scope": "frontend formula diagnostics"})
            return 0
        if args.mode == "kda-norm-candidate":
            candidates = kda_normalization_candidate()
            violations = {case: paired_violations(results) for case, results in candidates.items()}
            code = int(any(violations.values()))
            emit(candidates | dict(status="FAIL" if code else "PASS", violations=violations, exit_code=code))
            return code
        if args.mode == "layers":
            isolated = attention_reference()
            violations = [f"{case}.{name}" for case, metrics in isolated.items()
                          for name, result in metrics.items() if result["outside"]]
            failed |= bool(violations)
            emit(dict(isolated_fa2=isolated, violations=violations, status="FAIL" if violations else "PASS"))
        for arch, baseline, accelerated in (("mha", "math", "fa2"), ("kda", "scan", "fla")):
            if args.mode == "layers":
                cfg = dict(length=128, width=512, depth=6, stress=True)
                ref = run_arm(arch, baseline, **cfg)
                fast = run_arm(arch, accelerated, **cfg)
                emit_pair("bf16_backends", arch, paired(ref, fast))
                high = run_arm(arch, baseline, dtype="float32", **cfg)
                emit(dict(case="fp32_reference_vs_bf16_reference", arch=arch, results=paired(high, ref),
                          acceptance_status="NOT_RUN"))
                graph = run_arm(arch, accelerated, graph=True, **cfg)
                emit_pair("eager_vs_graph", arch, paired(fast, graph))
            else:
                cfg = dict(length=64, width=128, depth=2, steps=100)
                emit_pair("trajectory", arch, paired(run_arm(arch, baseline, **cfg), run_arm(arch, accelerated, **cfg)),
                          shape=cfg)
        code = int(failed)
        emit(dict(status="FAIL" if failed else "PASS", exit_code=code))
        return code


if __name__ == "__main__":
    raise SystemExit(main())
