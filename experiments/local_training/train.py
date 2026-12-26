"""Offline, single-device BF16 training screen. Use --mode to select independent changes."""
import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from nanochat.attention.dsa import DeepSeekSparseAttention
from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.recompute import configure_memory
from scripts.bench_dense_zh import gpu_samples

MODES = ("native", "compact", "indexed", "mlp", "block", "attention", "chunked", "swiglu",
         "adamw", "fused-adamw", "selective")


def configuration(a):
    if a.model == "d32":
        from scripts.model_scale import preview_model
        from scripts.training_cli import base_parser
        spec = json.loads(Path("runs/d32_formal.json").read_text())
        plan = json.loads(Path(spec["cycle"]).read_text())
        flags = next(s["args"] for s in plan["stages"] if s["mode"] == "base")
        args = base_parser().parse_args(flags)
        args.embedding_precision = spec["base_options"]["embedding-precision"]
        config = preview_model(args, spec["vocab_size"], "bfloat16").config
        return replace(config, n_layer=1, sequence_len=a.length, window_pattern="L")
    depth, width = {"tiny": (2, 256), "small": (6, 512), "hybrid": (8, 512)}[a.model]
    hybrid = a.model == "hybrid"
    return GPTConfig(n_layer=depth, n_head=width // 64, n_kv_head=width // 64, n_embd=width,
                     sequence_len=a.length, vocab_size=13000, window_pattern="L",
                     embedding_precision="C", ffn_activation="swiglu", compute_dtype="bfloat16",
                     attention_variant="kda+dsa" if hybrid else None,
                     sparse_budget=a.topk if hybrid else 128, dsa_top_k=None if hybrid else a.topk,
                     dsa_score_gap=None if hybrid else 4.)


def _checkpoint_layer(layer, selective):
    from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts
    forward = layer.forward
    options = {}
    if selective:
        def contexts():
            return create_selective_checkpoint_contexts([torch.ops.aten.mm.default, torch.ops.aten.bmm.default])
        options["context_fn"] = contexts

    def apply(*args, **kwargs):
        if layer.training and torch.is_grad_enabled():
            return checkpoint(forward, *args, use_reentrant=False, **options, **kwargs)
        return forward(*args, **kwargs)
    layer.forward = apply


def configure(model, mode, a):
    from nanochat.attention.indexed_train import indexed_training
    configure_memory(model, SimpleNamespace(loss_chunk_size=512 if mode == "chunked" else 0,
                                            recompute=mode if mode in ("mlp", "block") else "off"))
    count = 0
    for layer in model.transformer.h:
        attn = layer.attn
        attn.full_sequence_backend = "torch"
        if mode == "swiglu":
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction
            if layer.mlp.activation != "swiglu":
                raise ValueError("Expected SwiGLU")
            layer.mlp.activate = LigerSiLUMulFunction.apply
        if not isinstance(attn, DeepSeekSparseAttention):
            continue
        count += 1
        if mode == "indexed":
            attn.indexed_training = indexed_training(a.block, a.warps, a.stages)
        if mode == "compact":
            if (not attn.use_full_sequence(a.batch, a.length) or a.length < attn.top_k
                    or attn.top_k not in (32, 64, 128) or (attn.index_heads, attn.index_dim) != (4, 32)
                    or torch.are_deterministic_algorithms_enabled()):
                raise ValueError("compact needs the full BF16 Triton selector")
            attn.compact_selector = True
        if mode in ("attention", "selective"):
            _checkpoint_layer(attn, mode == "selective")
    if not count:
        raise ValueError("No DSA layers")


def build(a, mode, seed):
    torch.manual_seed(seed)
    config = configuration(a)
    with torch.device("cuda"):
        model = GPT(config)
        model.init_weights()
        for name, p in model.named_parameters():
            if name.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, std=.01)
    model.configure_attention_backend("cuda", "sdpa")
    configure(model, mode, a)
    if mode in ("adamw", "fused-adamw"):
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=mode == "fused-adamw", foreach=False)
    else:
        opt = model.setup_optimizer()
        for group in opt.param_groups:
            group["lr"] *= .01
    return model.train(), opt


def batch(a, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    rows = a.rows or a.batch
    if rows < a.batch or rows % a.batch:
        raise ValueError("global rows must be divisible by microbatch")
    tokens = torch.randint(13000, (rows, a.length+1), device="cuda", generator=generator)
    segments = torch.arange(a.length+1, device="cuda")[None, :] // (torch.arange(rows, device="cuda")[:, None] + 253)
    y = tokens[:, 1:].masked_fill(segments[:, :-1] != segments[:, 1:], -1)
    return tokens[:, :-1], y, segments[:, :-1]


def run(a, mode, seed):
    gc.collect()
    torch.cuda.empty_cache()
    model, opt = build(a, mode, seed)
    x, y, docs = batch(a, seed+1)
    valid = int(y.ne(-1).sum())
    if not valid:
        raise ValueError("No supervision")
    micro = list(zip(*(z.split(a.batch) for z in (x, y, docs)), strict=True))
    inputs = hashlib.sha256(b"".join(z.cpu().numpy().tobytes() for z in (x, y, docs))).hexdigest()
    p = next(layer.attn.c_proj.weight for layer in model.transformer.h
             if isinstance(layer.attn, DeepSeekSparseAttention))
    p0 = p.detach().clone()

    def step():
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * len(micro) + 2)]
        events[0].record()
        opt.zero_grad(set_to_none=True)
        sums = []
        for i, (mx, my, md) in enumerate(micro):
            loss = model(mx, my, document_ids=md, loss_reduction="sum") / valid
            events[2*i+1].record()
            loss.backward()
            events[2*i+2].record()
            sums.append(loss.detach())
        opt.step()
        events[-1].record()
        return events, sum(sums)

    with torch.compiler.set_stance("force_eager"):
        torch.cuda.reset_peak_memory_stats()
        for _ in range(a.warmup):
            step()
        torch.cuda.synchronize()
        cold = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with gpu_samples() as utilization:
            cpu, wall = time.process_time(), time.perf_counter()
            runs = [step() for _ in range(a.steps)]
            torch.cuda.synchronize()
            elapsed, cpu = time.perf_counter() - wall, time.process_time() - cpu
    rows = []
    for ev, loss in runs:
        segments = [s.elapsed_time(e) for s, e in zip(ev, ev[1:])]
        rows.append(dict(loss=loss.item(), ms=ev[0].elapsed_time(ev[-1]), forward=sum(segments[:-1:2]),
                         backward=sum(segments[1:-1:2]), optimizer=segments[-1]))
    if not all(math.isfinite(row["loss"]) and row["loss"] > 0 for row in rows):
        raise FloatingPointError("invalid loss")
    update = (p.detach() - p0).float().norm().item()
    if not math.isfinite(update) or update <= 0:
        raise ArithmeticError("missing parameter update")
    times = sorted(r["ms"] for r in rows)
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    return dict(mode=mode, seed=seed, input_sha256=inputs, supervised_per_step=valid,
                config=vars(a) | {"out": str(a.out)}, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, capability=torch.cuda.get_device_capability(),
                cpu_percent=100*cpu/elapsed, gpu_percent=statistics.mean(v[1] for v in utilization) if utilization else None,
                gpu_samples=len(utilization), min_free_mib=(torch.cuda.get_device_properties(0).total_memory/2**20 -
                    max(v[2] for v in utilization)) if utilization else None,
                peak_bytes=allocated, reserved_bytes=reserved, warmup_peak_bytes=cold, update_norm=update,
                seconds=elapsed, input_s=x.numel()*len(rows)/elapsed, effective_s=valid*len(rows)/elapsed,
                p50=statistics.median(times), p95=times[math.ceil(.95*len(times))-1],
                cv=statistics.pstdev(times)/statistics.mean(times), samples=rows)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("tiny", "small", "hybrid", "d32"), default="tiny")
    p.add_argument("--mode", nargs="+", choices=MODES, default=["native", "indexed"])
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--rows", type=int, default=0)
    p.add_argument("--topk", type=int, default=128)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--warps", type=int, default=4)
    p.add_argument("--stages", type=int, default=2)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if min(args.steps, args.warmup, args.repeat, args.batch, args.length) <= 0:
        raise ValueError("Expected positive sizes")
    with args.out.open("x") as stream:
        for trial in range(args.repeat):
            for choice in (args.mode[::-1] if trial % 2 else args.mode):
                result = run(args, choice, 2026 + trial)
                print(json.dumps(result, allow_nan=False), file=stream, flush=True)
                print(trial, choice, result["input_s"], result["peak_bytes"], result["samples"][-1])
