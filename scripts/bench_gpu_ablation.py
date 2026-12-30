"""Single GPU MoE ablations with identical data, initial weights and tokens/update."""
import argparse
import csv
import gc
from pathlib import Path
import statistics
import subprocess
import time

import torch

from nanochat.gpu_profiles import attention, detect, memory, projection, rmsnorm, runtime
from nanochat.gpu_profiles.graph import GraphedTrainStep
from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.experts import finish_routing
from scripts.ampere_verify import tensor_digest


# microbatch, backend, grouped, fused, CE, graph
CASES = {
    "default": (4, "fa2", True, True, True, True),
    "plain": (4, "sdpa", False, False, False, False),
    "grouped": (4, "sdpa", True, False, False, False),
    "fused": (4, "sdpa", True, True, False, False),
    "ce": (4, "sdpa", True, True, True, False),
    "sdpa": (4, "sdpa", True, True, True, True),
    "eager": (4, "fa2", True, True, True, False),
    "small": (2, "fa2", True, True, True, True),
    "large": (8, "fa2", True, True, True, True),
    "large_sdpa": (8, "sdpa", True, True, True, True),
}
TILES = {"m128": (128, 64), "n128": (64, 128), "mn128": (128, 128)}
for key in ("norm", "qk", "both"):
    CASES[key] = CASES["default"]
    CASES["large_" + key] = CASES["large"]
for key in TILES:
    CASES[key] = CASES["default"]
    CASES["large_" + key] = CASES["large"]


CASES["profile"] = CASES["default"]


def run(name, steps, rounds, capture_stream, *, sequence_len=1024, width=512, layers=4,
        vocab_size=8192, expert_width=1024):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cold_start = time.perf_counter()
    torch.manual_seed(2026)
    bs, backend, grouped, fused, ce, graph = CASES[name]
    warmup_steps = max(steps, (4 + (8 // bs) - 1) // (8 // bs))
    tokens_per_update = 8 * sequence_len
    cfg = GPTConfig(sequence_len=sequence_len, vocab_size=vocab_size, n_layer=layers, n_embd=width,
                    n_head=width // 64, n_kv_head=width // 64, compute_dtype="bfloat16",
                    experts=4, expert_top_k=2, expert_hidden_dim=expert_width)
    with torch.device("cuda"):
        model = GPT(cfg)
        model.init_weights()
        data = torch.randint(vocab_size, (warmup_steps + steps * rounds, 8, sequence_len + 1))
    initial_sha = tensor_digest(model.parameters())
    data_sha = tensor_digest([data])
    if name == "profile":
        from scripts.training_cli import base_parser
        parser = base_parser()
        args = parser.parse_args([])
        device = torch.device("cuda")
        profile = detect.select(args, device, parser)
        request = attention.training_default(profile, None, resuming=False)
        backend = attention.choose(profile, request, cfg, model.compute_dtype)
        bs = args.device_batch_size = memory.select_microbatch(profile, tokens_per_update, sequence_len, 1, 8)
    model.configure_attention_backend("cuda", backend)
    model.fused_softcap_ce = ce
    for block in model.transformer.h:
        layer = block.mlp
        layer.grouped, layer.fused, layer.monitor = grouped, fused, True
        layer.gemm_tile = TILES.get(name.removeprefix("large_"))
    if name == "profile":
        report = runtime.configure(model, args, device, False, profile)
        print(report, flush=True)
        graph = report["graph"]
    else:
        if name.removeprefix("large_") in ("norm", "both"):
            rmsnorm.install(model)
        if name.removeprefix("large_") in ("qk", "both"):
            projection.install(model)
    opt = model.setup_optimizer()
    for group in opt.param_groups:
        group["lr"] *= .02
    capture = GraphedTrainStep(model, {}) if graph else None
    if capture:
        # Reuse one stream so cuBLAS workspaces do not grow between trials.
        capture.stream = capture_stream
    times = []
    gpu_step_ms = []
    cursor = 0
    for r in range(rounds + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        round_steps = steps if r else warmup_steps
        timers = []
        for _ in range(round_steps):
            if r:
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
            model.zero_grad(set_to_none=True)
            total = 0
            for batch in data[cursor].split(bs):
                x, y = batch[:, :-1], batch[:, 1:]
                if capture:
                    loss = capture(x, y, tokens_per_update)
                else:
                    loss = model(x, y, loss_reduction="sum")
                    (loss / tokens_per_update).backward()
                total = total + loss.detach()
            opt.step()
            finish_routing(model)
            cursor += 1
            if r:
                end.record()
                timers.append((begin, end))
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / round_steps
        if not r and capture and not capture.replays:
            raise RuntimeError("CUDA Graph did not complete a replay before measurement")
        if r:
            times.append(elapsed)
            gpu_step_ms.extend(begin.elapsed_time(end) for begin, end in timers)
        else:
            cold_seconds = time.perf_counter() - cold_start
        assert torch.isfinite(total)
    if graph:
        assert capture.replays and not capture.fallbacks
    duration = statistics.median(times)
    quantiles = torch.tensor(gpu_step_ms, device="cpu").quantile(torch.tensor([.50, .95, .99], device="cpu"))
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return dict(case=name, baseline_commit=revision.stdout.strip(), seed=2026, batch=bs,
                precision=cfg.compute_dtype, sequence_len=sequence_len, width=width, layers=layers,
                expert_width=expert_width, vocab_size=vocab_size, gradient_accumulation=8 // bs,
                initial_weights_sha256=initial_sha, dataset_sha256=data_sha, tokenizer_sha256=None,
                global_batch_tokens=tokens_per_update, warmup_steps=warmup_steps,
                measured_steps=steps, repeats=rounds, requested_backend=backend, backend=model.attention_backend,
                tokens_s=round(tokens_per_update/duration), valid_tokens_s=round(tokens_per_update/duration),
                cold_start_seconds=round(cold_seconds, 6),
                p50_gpu_step_ms=round(quantiles[0].item(), 3), p95_gpu_step_ms=round(quantiles[1].item(), 3),
                p99_gpu_step_ms=round(quantiles[2].item(), 3),
                ms=round(duration*1000, 2), peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20),
                last_loss=round(total.item()/tokens_per_update, 6), replays=capture.replays if graph else 0,
                captures=int(capture is not None and capture.graph is not None),
                fallbacks=capture.fallbacks if capture is not None else 0,
                samples_ms=" ".join(f"{t*1000:.2f}" for t in times),
                gpu=torch.cuda.get_device_name(), compute_capability=".".join(map(str, torch.cuda.get_device_capability())),
                cuda_version=torch.version.cuda, torch_version=torch.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["default", "profile", "default"])
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--sequence-len", type=int, default=1024)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--expert-width", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=Path("gpu_ablation.csv"))
    args = parser.parse_args()
    if (min(args.steps, args.rounds, args.layers, args.width, args.expert_width) < 1
            or min(args.sequence_len, args.vocab_size) < 2 or args.width % 64 or args.expert_width % 64):
        parser.error("Expected positive budgets, a valid context and vocabulary, and widths divisible by 64")
    if not torch.cuda.is_available():
        parser.error("The GPU ablation requires CUDA")
    capture_stream = torch.cuda.Stream()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = None
        for name in args.cases:
            row = run(name, args.steps, args.rounds, capture_stream, sequence_len=args.sequence_len,
                      width=args.width, layers=args.layers, vocab_size=args.vocab_size,
                      expert_width=args.expert_width)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
