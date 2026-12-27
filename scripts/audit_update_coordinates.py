"""Replay the real packed 512-token gate; retain AdamW evidence for every failed coordinate."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from scripts.bench_kda_mha import build, data, optimizer_for, normalize_accumulated_gradients
from scripts.audit_attention_consistency import errors


def run(path, dest):
    spec = json.loads(path.read_text())["arguments"]
    cfg = SimpleNamespace(**spec)
    cfg.dataset, cfg.tokenizer = Path(cfg.dataset), Path(cfg.tokenizer)
    source = data(cfg, 512, "cuda")
    batches = []
    for _ in range(cfg.accum):
        x, y, opts, n = next(source)
        batches.append((x.clone(), y.clone(), {k: v.clone() for k, v in opts.items()}, n))
    active = torch.cat([x.flatten() for x, _, _, _ in batches]).unique().cpu()
    arms = []
    for ref in (True, False):
        model, _, _, context = build(cfg, 512, ref)
        opt = optimizer_for(model, 512 * cfg.accum)
        for block in model.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=0.02)
        initial = {k: p.detach().cpu() for k, p in model.named_parameters()}
        if arms:
            assert all(torch.equal(p, arms[0][0][k]) for k, p in initial.items())
        with context:
            for x, y, opts, _ in batches:
                (model(x, y, loss_reduction="sum", **opts) / (512 * cfg.accum)).backward()
        normalize_accumulated_gradients(model, 512 * cfg.accum, sum(row[-1] for row in batches))
        grads = {k: p.grad.detach().cpu() for k, p in model.named_parameters() if p.grad is not None}
        opt.step()
        weights = {k: p.detach().cpu() for k, p in model.named_parameters()}
        moment = {}
        for k in ("lm_head.weight", "transformer.wte.weight"):
            p = dict(model.named_parameters())[k]
            group = next(g for g in opt.param_groups if any(p is t for t in g["params"]))
            moment[k] = (
                opt.state[p]["exp_avg"].cpu(),
                opt.state[p]["exp_avg_sq"].cpu(),
                {n: group[n] for n in ("lr", "eps", "weight_decay", "betas")},
            )
        arms.append((initial, grads, weights, moment, opt.last_step_stats["clip_coefficient"]))
        del model, opt
    assert arms[0][1].keys() == arms[1][1].keys()
    result = {}
    for k in arms[0][1]:
        w = arms[0][0][k]
        steps = [arm[2][k].double() - w.double() for arm in arms]
        result[k] = dict(
            gradient=errors(arms[0][1][k], arms[1][1][k], 0.001, 0.05),
            updates=[s.norm().item() for s in steps],
            update_error=errors(*steps, 6e-4, 1e-5),
        )
        if k not in arms[0][3]:
            continue
        mask = ~torch.isclose(arms[1][2][k], arms[0][2][k], atol=6e-4, rtol=1e-5)
        indices = mask.nonzero()
        record = dict(indices=indices, active_input_rows=active)
        result[k]["weight_outside"] = len(indices)
        result[k]["outside_on_used_input_rows"] = int(torch.isin(indices[:, 0], active).sum())
        for idx, (initial, grad, final, mom, clip) in enumerate(arms):
            m, v, group = mom[k]
            clipped = grad[k][mask].double() * clip
            decay = -group["lr"] * group["weight_decay"] * w[mask].double()
            adaptive = -group["lr"] * clipped / (clipped.abs() + group["eps"])
            record[str(idx)] = dict(
                raw=grad[k][mask],
                m=m[mask],
                v=v[mask],
                clip=clip,
                **group,
                actual=steps[idx][mask],
                initial=w[mask],
                decay=decay,
                adaptive=adaptive,
                oracle=decay + adaptive,
            )
        torch.save(record, dest / f"{cfg.arch}-{k}.pt")
    return dict(arch=cfg.arch, valid=[row[-1] for row in batches], metrics=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--norm-candidate", action="store_true")
    variant.add_argument("--dakk-candidate", action="store_true")
    variant.add_argument("--kda-only", action="store_true")
    args = p.parse_args()
    with args.output.open("x") as f:
        for arch in ("kda",) if args.norm_candidate or args.dakk_candidate or args.kda_only else ("mha", "kda"):
            path = Path("outputs/fa_consistency_c025327") / f"original-gate-{arch}.json"
            if args.norm_candidate:
                import fla.ops.kda as kda
                from scripts.audit_delta_frontend import fla_norm_saved_fp32

                original = kda.chunk_kda

                def candidate(q, k, *rest, **kwargs):
                    if not kwargs.pop("use_qk_l2norm_in_kernel"):
                        raise ValueError("Expected internal Q/K normalization")
                    q, k = (fla_norm_saved_fp32(t) for t in (q, k))
                    return original(q, k, *rest, use_qk_l2norm_in_kernel=False, **kwargs)

                with patch.object(kda, "chunk_kda", candidate):
                    row = run(path, args.output.parent)
            elif args.dakk_candidate:
                from importlib import import_module
                from scripts.audit_kda_backward_stages import compensate_dakk

                module = import_module("fla.ops.kda.chunk_bwd")
                impl = compensate_dakk(module.chunk_kda_bwd_wy_dqkg)
                with patch.object(module, "chunk_kda_bwd_wy_dqkg", side_effect=impl) as hooked:
                    row = run(path, args.output.parent)
                    if not hooked.call_count:
                        raise RuntimeError("The model did not execute the WY backward kernel")
                    row["compensated_calls"] = hooked.call_count
            else:
                row = run(path, args.output.parent)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
