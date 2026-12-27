"""Single GPU MoE ablations with identical data, initial weights and tokens/update."""
import argparse
import csv
import gc
import statistics
import time

import torch

from nanochat.attention.fa2_train import GraphedTrainStep
from nanochat.gpu_profiles import attention, detect, memory, projection, rmsnorm, runtime
from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.experts import finish_routing


# microbatch, backend, grouped, fused, CE, graph, chunk, recompute
CASES = {
    "default": (4, "fa2", True, True, True, True, 0, "off"),
    "plain": (4, "sdpa", False, False, False, False, 0, "off"),
    "grouped": (4, "sdpa", True, False, False, False, 0, "off"),
    "fused": (4, "sdpa", True, True, False, False, 0, "off"),
    "ce": (4, "sdpa", True, True, True, False, 0, "off"),
    "sdpa": (4, "sdpa", True, True, True, True, 0, "off"),
    "eager": (4, "fa2", True, True, True, False, 0, "off"),
    "chunk": (4, "fa2", True, True, True, True, 1024, "off"),
    "recompute": (4, "fa2", True, True, True, True, 0, "block"),
    "small": (2, "fa2", True, True, True, True, 0, "off"),
    "large": (8, "fa2", True, True, True, True, 0, "off"),
    "large_sdpa": (8, "sdpa", True, True, True, True, 0, "off"),
}
TILES = {"m128": (128, 64), "n128": (64, 128), "mn128": (128, 128)}
for key in ("norm", "qk", "both"):
    CASES[key] = CASES["default"]
    CASES["large_" + key] = CASES["large"]
for key in TILES:
    CASES[key] = CASES["default"]
    CASES["large_" + key] = CASES["large"]


CASES["profile"] = CASES["default"]


def run(name, steps, rounds, capture_stream):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(2026)
    bs, backend, grouped, fused, ce, graph, chunk, recompute = CASES[name]
    warmup_steps = max(steps, (4 + (8 // bs) - 1) // (8 // bs))
    cfg = GPTConfig(sequence_len=1024, vocab_size=8192, n_layer=4, n_embd=512,
                    n_head=8, n_kv_head=8, compute_dtype="bfloat16",
                    experts=4, expert_top_k=2, expert_hidden_dim=1024)
    with torch.device("cuda"):
        model = GPT(cfg)
        model.init_weights()
        data = torch.randint(8192, (warmup_steps + steps * rounds, 8, 1025))
    if name == "profile":
        from scripts.training_cli import base_parser
        parser = base_parser()
        args = parser.parse_args([])
        device = torch.device("cuda")
        profile = detect.select(args, device, parser)
        backend = attention.choose(profile, None, cfg, model.compute_dtype, False, "full") or backend
        bs = args.device_batch_size = memory.select_microbatch(profile, 8192, 1024, 1, 8)
    model.configure_attention_backend("cuda", backend)
    model.fused_softcap_ce = ce
    model.loss_chunk_size = chunk
    model.recompute_mode = recompute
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
    cursor = 0
    for r in range(rounds + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        round_steps = steps if r else warmup_steps
        for _ in range(round_steps):
            model.zero_grad(set_to_none=True)
            total = 0
            for batch in data[cursor].split(bs):
                x, y = batch[:, :-1], batch[:, 1:]
                if capture:
                    loss = capture(x, y, 8192)
                else:
                    loss = model(x, y, loss_reduction="sum")
                    (loss / 8192).backward()
                total = total + loss.detach()
            opt.step()
            finish_routing(model)
            cursor += 1
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / round_steps
        if not r and capture and not capture.replays:
            raise RuntimeError("CUDA Graph did not complete a replay before measurement")
        if r:
            times.append(elapsed)
        assert torch.isfinite(total)
    if graph:
        assert capture.replays and not capture.fallbacks
    duration = statistics.median(times)
    return dict(case=name, batch=bs, backend=backend, tokens_s=round(8192/duration),
                ms=round(duration*1000, 2), peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
                reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20),
                last_loss=round(total.item()/8192, 6), replays=capture.replays if graph else 0,
                samples_ms=" ".join(f"{t*1000:.2f}" for t in times),
                gpu=torch.cuda.get_device_name(), torch_version=torch.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["default", "profile", "default"])
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", default="gpu_ablation.csv")
    args = parser.parse_args()
    capture_stream = torch.cuda.Stream()
    with open(args.output, "x", newline="") as f:
        writer = None
        for name in args.cases:
            row = run(name, args.steps, args.rounds, capture_stream)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
