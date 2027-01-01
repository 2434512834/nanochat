"""Measure complete CUDA optimizer updates on reproducible synthetic documents."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.attention.config import BUDGETED, VARIANTS, VENDORS
from nanochat.attention_report import hybrid_execution, package_version, profile_attention_call
from nanochat.gpt import GPT, GPTConfig
import nanochat.attention.qsa as qsa_source
import nanochat.attention.dsa as dsa_source
import nanochat.attention.csa2 as csa_source
import nanochat.attention.fla_train as fla_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("mha", "gqa-2", "gqa-4", "mla", *VENDORS))
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--full", choices=("standard", "torch", "fla"),
                        default="standard")
    parser.add_argument("--dense", choices=("sdpa", "sdpa-math", "sdpa-auto", "sdpa-flash", "fa2"), default="sdpa")
    parser.add_argument("--minimind3", action="store_true", help="Use the 64M MiniMind-3 Dense profile")
    parser.add_argument("--batch-size", type=int, help="Override the default synthetic batch size")
    parser.add_argument("--packed-documents", action="store_true", help="Put two isolated documents in each input row")
    parser.add_argument("--qsa", choices=("reference", "compact", "triton"), default="compact")
    parser.add_argument("--dsa", choices=("compact", "indexed"), default="compact")
    parser.add_argument("--refresh", type=float)
    parser.add_argument("--graph-pair", choices=("eager", "graph"),
                        help="Use the same summed-loss microstep for a CUDA Graph A/B")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    t = args.length
    if t < 8 or (args.batch_size is None and t < 4096 and 4096 % t) or min(args.warmup, args.steps) < 2:
        parser.error("Require T >= 8 and two warmup/measurement steps. Provide --batch-size for other lengths.")
    if (args.minimind3 and args.route != "gqa-4") or (args.batch_size is not None and args.batch_size < 1):
        parser.error("MiniMind-3 requires gqa-4 and batch size must be positive")
    benchmark(args)


def benchmark(args):
    t = args.length
    b = args.batch_size or max(1, 4096 // t)
    name = args.route
    config = GPTConfig(
        sequence_len=t, vocab_size=13000, n_layer=4, n_embd=512, n_head=8,
        n_kv_head={"gqa-2": 2, "gqa-4": 4}.get(name, 8),
        compute_dtype="bfloat16", window_pattern="L", use_mla=name == "mla",
        attention_variant=name if name in VARIANTS else None,
        dsa_top_k=128 if name == "dsa" else None,
        qsa_budget=128 if name == "gdn+qsa" else None,
        qsa_attention_backend=args.qsa if name == "gdn+qsa" else "compact", sparse_budget=128,
        index_refresh_threshold=args.refresh,
    )
    if args.minimind3:
        config = GPTConfig(sequence_len=t, vocab_size=6400, n_layer=8, n_embd=768, n_head=8, n_kv_head=4,
                           ffn_hidden_dim=2432, text_profile="minimind3", tie_word_embeddings=True,
                           compute_dtype="bfloat16", embedding_precision="C", window_pattern="L")
    torch.manual_seed(1234)
    with redirect_stdout(sys.stderr):
        with torch.device("cuda"):
            model = GPT(config)
            model.init_weights()
        model.configure_attention_backend("cuda", args.dense, packed=args.packed_documents)
    if args.dsa == "indexed" and name != "dsa":
        raise ValueError("Indexed DSA requires the dsa route")
    if name == "dsa" and args.dsa == "indexed" and args.full != "standard":
        raise ValueError("Indexed DSA cannot be combined with whole-sequence execution")
    for block in model.transformer.h:
        block.attn.full_sequence_backend = None if args.full == "standard" else args.full
    if name == "dsa" and args.dsa == "indexed":
        from nanochat.attention.indexed_train import enable_indexed_training
        enable_indexed_training(model, b, t)
    if args.minimind3:
        with redirect_stdout(sys.stderr):
            optim = model.setup_optimizer(matrix_optimizer="adamw", adamw_matrix_lr=3e-4, embedding_lr=3e-4)
    else:
        optim = mixed_optimizer(model, lr=3e-4)

    gen = torch.Generator().manual_seed(1024)
    tokens = torch.randint(config.vocab_size, (b, t + 1), generator=gen)
    x, y = tokens[:, :-1].cuda(), tokens[:, 1:].contiguous().cuda()
    forward_options = {}
    if args.packed_documents:
        docs = (torch.arange(t, device=x.device) >= t // 2).to(torch.int32)
        forward_options["document_ids"] = docs.expand(b, -1).contiguous()
        y[:, t // 2 - 1] = -1
    valid = y.numel()
    if args.packed_documents:
        valid -= b
    graph_mode = getattr(args, "graph_pair", None)
    graph_step = None
    if graph_mode == "graph":
        if args.packed_documents:
            raise ValueError("The benchmark graph path requires unpacked inputs")
        from nanochat.gpu_profiles.graph import GraphedTrainStep, graph_blocker
        launch = SimpleNamespace(cuda_graph="on", fp8=False, continual_config=None,
                                 device_batch_size=b)
        reason = graph_blocker(model, launch, x.device, False)
        if reason:
            raise ValueError(f"CUDA Graph unavailable: {reason}")
        model.require_graph = True
        graph_step = GraphedTrainStep(model, {}, single_backward=True, preserve_none=True)

    def step():
        optim.zero_grad(set_to_none=True)
        if graph_step is not None:
            loss = graph_step(x, y, valid) / valid
        else:
            if graph_mode == "eager":
                loss = model(x, y, loss_reduction="sum", **forward_options) / valid
            else:
                loss = model(x, y, **forward_options)
            loss.backward()
        optim.step()
        return loss.detach()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps + 1)]
    loss_samples = []
    start = time.perf_counter()
    cpu_start = time.process_time()
    for event in events[:-1]:
        event.record()
        loss_samples.append(step())
    events[-1].record()
    events[-1].synchronize()
    seconds = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start
    peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    steps_ms = [a.elapsed_time(z) for a, z in zip(events, events[1:])]
    losses = torch.stack(loss_samples)
    if not losses.isfinite().all().item():
        raise RuntimeError("nonfinite measured losses")
    if not all(p.grad is not None and p.grad.isfinite().all().item() for p in model.parameters()
               if p.requires_grad):
        raise RuntimeError("missing or nonfinite parameter gradient")
    row = vars(args) | {
        "trace": str(args.trace) if args.trace else None,
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "versions": {key: package_version(key) for key in ("triton", "flash-attn", "fla-core")},
        "source_sha256": {
            Path(module.__file__).name: sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (qsa_source, dsa_source, csa_source, fla_source)
        },
        "batch": b, "input": b * t, "valid": valid, "dtype": str(model.compute_dtype),
        "kv_heads": config.n_kv_head, "budget": 128 if name in (*BUDGETED, "dsa", "gdn+qsa") else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "attention_parameters": sum(p.numel() for block in model.transformer.h for p in block.attn.parameters()),
        "layers": [type(block.attn).__name__ for block in model.transformer.h],
        "selected_dense": model.attention_backend, "observed": hybrid_execution(model),
        "seconds": seconds, "process_cpu_seconds": cpu_seconds,
        "graph_replays": graph_step.replays if graph_step is not None else 0,
        "graph_fallbacks": graph_step.fallbacks if graph_step is not None else 0,
        "wall_input_tps": b * t * args.steps / seconds,
        "wall_valid_tps": valid * args.steps / seconds,
        "event_valid_tps": valid * args.steps * 1000 / sum(steps_ms),
        "p50_ms": statistics.median(steps_ms),
        "p95_ms": statistics.quantiles(steps_ms, n=20, method="inclusive")[18],
        "step_ms": steps_ms, "peak_mib": peak / 2**20, "reserved_mib": reserved / 2**20,
        "first_loss": losses[0].item(), "last_loss": losses[-1].item(),
    }
    if args.minimind3:
        row["training_attention"] = profile_attention_call(
            model, lambda: model(x, y, **forward_options), requested=args.dense, document_mask=args.packed_documents,
        )
    print(json.dumps(row, allow_nan=False), flush=True)
    if args.trace:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities, profile_memory=True) as prof:
            step()
        args.trace.write_text(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30),
                              encoding="utf-8")


if __name__ == "__main__":
    main()
