"""Run with python -m scripts.bench_moe_speed on one CUDA GPU.

Alternates backends on a continuing training run. Each round uses the same
batches per backend, with one warmup round discarded. The benchmark overrides
NANOCHAT_MOE_GROUPED, NANOCHAT_MOE_FUSED and NANOCHAT_FUSED_CE. The graph
mode captures a complete fixed-shape optimizer step with all fusions enabled.
"""
import os
from statistics import median
from time import perf_counter

import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.training_routes.experts import SparseExperts


def benchmark(experts, k, width):
    torch.manual_seed(2026)
    cfg = GPTConfig(sequence_len=1024, vocab_size=8192, n_layer=4, n_embd=512,
                    n_head=8, n_kv_head=8, compute_dtype="bfloat16",
                    experts=experts, expert_top_k=k, expert_hidden_dim=width)
    bs = int(os.getenv("MOE_BATCH", "2"))
    data = torch.randint(8192, (32, bs, 1025), device="cuda")
    with torch.device("cuda"):
        model = GPT(cfg)
        model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True, capturable=True)
    layers = [m for m in model.modules() if isinstance(m, SparseExperts)]
    if layers:
        probe = torch.empty((1, cfg.n_embd), dtype=torch.bfloat16, device="cuda")
        for layer in layers:
            layer.grouped = True
            if not layer._can_group(probe):
                raise RuntimeError("This GPU or expert configuration cannot run grouped dispatch")
    modes = (os.getenv("MOE_MODES", "local grouped fused ce graph") if layers
             else os.getenv("DENSE_MODES", "dense ce graph")).split()
    allowed = {"local", "grouped", "fused", "ce", "graph"} if layers else {"dense", "ce", "graph"}
    if not modes or set(modes) - allowed:
        raise ValueError(f"Choose benchmark modes from {sorted(allowed)}")
    static = data[0].clone()
    graph = None

    def step(batch):
        optimizer.zero_grad(set_to_none=True)
        loss = model(batch[:, :-1], targets=batch[:, 1:])
        loss.backward()
        optimizer.step()
        return loss.detach()

    times = {mode: [] for mode in modes}
    peaks = {}
    steps = int(os.getenv("MOE_STEPS", "50"))
    for i in range(int(os.getenv("MOE_ROUNDS", "6")) * len(modes)):
        mode = modes[i % len(modes)]
        model.fused_softcap_ce = mode in ("ce", "graph")
        for layer in layers:
            layer.grouped = mode != "local"
            layer.fused = mode in ("fused", "ce", "graph")
        if mode == "graph" and graph is None:
            for batch in data[:5]:
                step(batch)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured_loss = step(static)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for j in range(steps):
            batch = data[(steps*(i // len(modes))+j) % len(data)]
            if mode == "graph":
                static.copy_(batch)
                graph.replay()
                loss = captured_loss
            else:
                loss = step(batch)
        torch.cuda.synchronize()
        times[mode].append((perf_counter() - start) * 1000 / steps)
        peaks[mode] = torch.cuda.max_memory_allocated()
        assert torch.isfinite(loss).item()
    for mode, samples in times.items():
        ms = median(samples[1:])
        print(mode, experts, k, width, sum(p.numel() for p in model.parameters()),
              round(ms, 2), round(bs*1024000/ms), round(peaks[mode]/2**20) if mode != "graph" else "-",
              [round(t, 2) for t in samples[1:]], flush=True)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__)
    print("mode experts k width params ms/step tokens/s peak_MiB samples_ms")
    with torch.cuda.stream(torch.cuda.Stream()):
        cases = [(0, 1, None), (4, 2, 1024), (4, 1, 2048), (4, 2, 2048), (4, 2, 768), (4, 1, 1024)]
        for idx in os.getenv("MOE_CASES", "0 1 2 3").split():
            case = cases[int(idx)]
            benchmark(*case)
