"""Isolated single-rank BASE and supervised experiments, with explicit immutable resumes."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import math
import os
from pathlib import Path
import statistics
import time

import torch

from nanochat.training_routes.decay import experimental_lr_multiplier
from nanochat.hardware_metrics import gpu_samples

from .checkpoint import publish, read, record, restore, save, source_id
from .config import ArchivedTraining, load
from .data import prepare, supervised, supervised_dev
from .evaluation import cache_probe, evaluate
from .model import Routed, build


def require_current_training(recipe):
    if isinstance(recipe.training, ArchivedTraining):
        raise ValueError("Archived optimizer settings are read-only")
    return recipe.training


def make_optimizer(net):
    t = require_current_training(net.recipe)
    return net.setup_optimizer(
        unembedding_lr=t.lr, embedding_lr=t.lr, matrix_lr=t.lr,
        scalar_lr=t.lr, weight_decay=t.decay, adamw_weight_decay=t.decay,
    )


def count_parameters(net):
    total = sum(p.numel() for p in net.parameters())
    extra = sum(
        (b.mlp.total_experts - b.mlp.k) * sum(p.numel() for p in b.mlp.experts[0].parameters())
        for b in net.transformer.h
        if isinstance(b.mlp, Routed)
    )
    dense = set(net.recipe.model.layers) == {"dense"}
    return dict(
        total=total,
        active_per_token_upper=total - extra,
        linear_flops_per_token=6 * net.num_matmul_params(),
        dense_flops_estimate_per_token=net.estimate_flops() if dense else None,
    )


@torch.no_grad()
def validate_loss(net, batch):
    net.eval()
    total = sum(net(x, y, loss_reduction="sum").double() for x, y in zip(*batch))
    loss = float(total / batch[1].ne(-1).sum())
    if not math.isfinite(loss):
        raise RuntimeError("Nonfinite validation loss")
    return loss


def routing(net, tokens):
    rows = []
    for block in net.transformer.h:
        layer = block.mlp
        if isinstance(layer, Routed):
            counts = layer.pending_counts
            expected = tokens * layer.k
            if counts is None or int(counts.sum()) != expected:
                raise RuntimeError("Incomplete routing counts")
            cap = layer.capacity(tokens)
            served = counts if cap is None else counts.clamp_max(cap)
            rows.append(
                dict(
                    requested=counts.tolist(),
                    served=served.tolist(),
                    active=int(served.gt(0).sum()),
                    dropped_assignments=int((counts - served).sum()),
                    capacity=cap,
                )
            )
            layer.pending_counts = None
    return rows


def step(net, opt, batch, index):
    m, t = net.recipe.model, require_current_training(net.recipe)
    if not 0 <= index < t.steps or batch[0].shape != batch[1].shape:
        raise ValueError("Invalid training position or shape")
    left = index * t.accumulation
    xs, ys = (a[left : left + t.accumulation] for a in batch)
    labels = int(ys.ne(-1).sum())
    if not labels or len(xs) != t.accumulation or len(ys) != t.accumulation:
        raise ValueError("Empty or incomplete training window")
    net.train()
    opt.zero_grad(set_to_none=True)
    lr = t.lr * experimental_lr_multiplier(
        index, t.steps, t.warmup, (t.steps - t.warmup - 1) / t.steps, t.min_lr_ratio, t.scheduler
    )
    for group in opt.param_groups:
        group["lr"] = lr
    params = [p for p in net.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    cuda = xs.is_cuda
    if cuda:
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
    start, cpu = time.perf_counter(), time.process_time()
    routes, losses = [], []
    for x, y in zip(xs, ys, strict=True):
        loss = net(x, y, loss_reduction="sum", router_balance=m.experts.balance) / labels
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite objective")
        loss.backward()
        losses.append(loss.detach())
        if m.experts.count:
            routes.append(routing(net, x.numel()))
    norm = torch.nn.utils.clip_grad_norm_(params, t.clip, error_if_nonfinite=True)
    if norm <= 0:
        raise RuntimeError("Zero gradient")
    layer_norms = [
        torch.stack([p.grad.float().norm() for p in b.parameters() if p.grad is not None]).norm()
        for b in net.transformer.h
    ]
    opt.step()
    if cuda:
        end.record()
        end.synchronize()
    wall, process = time.perf_counter() - start, time.process_time() - cpu
    elapsed = begin.elapsed_time(end) / 1000 if cuda else wall
    with torch.no_grad():
        delta = torch.stack([(p - old).float().norm() for p, old in zip(params, before)])
        moments = [v for state in opt.state.values() for v in state.values() if torch.is_tensor(v)]
        if (
            not torch.isfinite(delta).all()
            or not delta.any()
            or not moments
            or not all(
                torch.stack([v.isfinite().all() for v in moments if v.is_cuda == flag]).all()
                for flag in {v.is_cuda for v in moments}
            )
        ):
            raise RuntimeError("Invalid update or optimizer state")
    return dict(
        step=index + 1,
        lr=lr,
        objective=float(sum(losses)),
        labels=labels,
        gradient_before_clip=float(norm),
        layer_grad_after_clip=torch.stack(layer_norms).tolist(),
        update_norm=float(delta.norm()),
        changed_tensors=int(delta.gt(0).sum()),
        optimizer_states=len(opt.state),
        routed=routes,
        wall_s=wall,
        cpu_process_s=process,
        event_s=elapsed if cuda else None,
        effective_tps=labels / elapsed,
        tokens_per_second=xs.numel() / elapsed,
    )


@torch.inference_mode()
def inspect_layers(net, x):
    net.eval()
    rms = {}

    def capture(index):
        def collect(module, args, result):
            rms[index] = [
                float(z.float().square().mean().sqrt()) for z in (args[0], result, result - args[0])
            ]

        return collect

    hooks = [b.register_forward_hook(capture(i)) for i, b in enumerate(net.transformer.h)]
    try:
        net(x, logits_mode="last")
    finally:
        for hook in hooks:
            hook.remove()
    return rms


def environment(device):
    return dict(
        torch=str(torch.__version__),
        device=str(device),
        threads=torch.get_num_threads(),
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        cuda=torch.version.cuda,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )


def run(recipe, root, out, device, *, resume=None, stop_after=None, parent=None, data=None):
    if int(os.getenv("WORLD_SIZE", "1")) != 1 or int(os.getenv("RANK", "0")) != 0:
        raise ValueError("Single rank only")
    t = require_current_training(recipe)
    if (t.stage == "sft") != (parent is not None):
        raise ValueError("Supply --sft-from exactly for SFT recipes")
    end = t.steps if stop_after is None else stop_after
    if not 1 <= end <= t.steps:
        raise ValueError("Stop outside configured budget")
    if device.type == "cuda" and (
        not torch.cuda.is_available() or (t.precision == "bfloat16" and not torch.cuda.is_bf16_supported())
    ):
        raise RuntimeError("Requested CUDA precision unavailable")
    out.mkdir(parents=True, exist_ok=False)
    record(out / "config.json", asdict(recipe))
    tok, train, val, sources = data if data is not None else prepare(root, recipe)
    sources = dict(sources)
    publish(out / "tokenizer.json", tok.to_snapshot_bytes())
    torch.manual_seed(t.seed)
    net = build(recipe, device)
    opt = make_optimizer(net)
    identity = dict(
        config=asdict(recipe),
        sources=sources,
        source_code=source_id(recipe),
        environment=environment(device),
        stage="base",
    )
    if parent:
        state, parent_hash = read(parent)
        prev = state["identity"]
        if (
            prev["stage"] != "base"
            or state["cursor"] != prev["config"]["training"]["steps"]
            or prev["config"]["model"] != identity["config"]["model"]
            or prev["sources"]["tokenizer"] != sources["tokenizer"]
        ):
            raise ValueError("SFT parent requires completed matching BASE and tokenizer")
        if prev["sources"]["train"]["sha256"] != sources["train"]["sha256"] or (
            prev["sources"]["val"]["sha256"] != sources["val"]["sha256"]
        ):
            raise ValueError("Parent corpus mismatch")
        net.load_state_dict(state["model"], strict=True)
        train, corpus = supervised(tok, recipe)
        sources.pop("train")
        identity.update(stage="sft", parent_sha256=parent_hash, supervised=corpus)
        del state
    record(out / "identity.json", identity)
    steps = restore(resume, net, opt, identity) if resume else []
    cursor = len(steps)
    if cursor >= end:
        raise ValueError("No remaining updates")
    train, val = (tuple(x.to(device) for x in pair) for pair in (train, val))
    validation = tuple(b.to(device) for b in supervised_dev(tok, recipe)) if parent else None
    initial_sft = validate_loss(net, validation) if parent else None
    initial = validate_loss(net, val)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sample_device = (
        device.type == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] == "0"
    )
    backend_ops = []
    with gpu_samples() if sample_device else nullcontext([]) as utilization:
        for i in range(cursor, end):
            profile = (
                torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
                if i == cursor
                else nullcontext()
            )
            with profile as trace:
                steps.append(step(net, opt, train, i))
            if trace is not None:
                backend_ops = sorted(
                    op.key for op in trace.key_averages() if "scaled_dot_product" in op.key
                )
            if (i + 1) % t.save_every == 0 or i + 1 == end:
                if source_id(recipe) != identity["source_code"]:
                    raise RuntimeError("Source files changed before save")
                path, sha = save(out, net, opt, identity, steps)
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    final = validate_loss(net, val)
    final_sft = validate_loss(net, validation) if parent else None
    net.eval()
    if end == t.steps:
        check = build(recipe, device)
        state, _ = read(path)
        check.load_state_dict(state["model"], strict=True)
        if any(not torch.equal(x, y) for x, y in zip(check.parameters(), net.parameters(), strict=True)):
            raise RuntimeError("Reloaded parameters differ")
        del state
        check.eval()
        probes = cache_probe(check, val[0][0, :1])
        rows = evaluate(check, tok)
        record(out / "predictions.json", rows)
    else:
        probes, rows = None, []
    summary = {}
    for name in sorted({r["suite"] for r in rows}):
        group = [r for r in rows if r["suite"] == name]
        summary[name] = dict(
            correct=sum(int(r["passed"]) for r in group),
            total=len(group),
            errors=sum("error" in r for r in group),
        )
    measured = steps[max(t.warmup, cursor + 1) :]
    samples = [u for _, u, _ in utilization] if device.type == "cuda" else []
    info = dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        identity=identity,
        steps=steps,
        backend_ops=backend_ops,
        checkpoint=sha,
        cursor_start=cursor,
        completed=end == t.steps,
        validation=[initial, final],
        sft_dev=[initial_sft, final_sft] if parent else None,
        parameters=count_parameters(net),
        layer_rms_in_out_delta=inspect_layers(net, val[0][0, :1]),
        cache=probes,
        scores=summary,
        peak_train_mib=peak,
        gpu_samples=len(samples),
        gpu_mean_pct=statistics.mean(samples) if samples else None,
        median_tps=statistics.median(s["tokens_per_second"] for s in measured) if measured else None,
    )
    if source_id(recipe) != identity["source_code"]:
        raise RuntimeError("Source files changed during training")
    record(out / "result.json", info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipes", type=Path, nargs="+")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--sft-from", type=Path)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    names = [path.stem for path in args.recipes]
    if len(set(names)) != len(names) or (len(names) > 1 and (args.resume or args.sft_from)):
        parser.error("Use unique names and one recipe for resume or SFT")
    recipes = [load(p) for p in args.recipes]
    for recipe in recipes:
        require_current_training(recipe)
    args.out.mkdir(parents=True, exist_ok=False)
    data, key = None, None
    for name, recipe in zip(names, recipes):
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        current = recipe.data, recipe.model.vocab, recipe.model.context, recipe.training
        if current != key:
            data, key = prepare(args.dataset, recipe), current
        result = run(
            recipe,
            args.dataset,
            args.out / name,
            torch.device(args.device),
            resume=args.resume,
            stop_after=args.stop_after,
            parent=args.sft_from,
            data=data,
        )
        print(name, result["validation"], result["scores"], result["median_tps"], flush=True)


if __name__ == "__main__":
    main()
