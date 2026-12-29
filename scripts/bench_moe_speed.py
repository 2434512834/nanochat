"""Run with python -m scripts.bench_moe_speed on one CUDA GPU.

Each mode gets five eager setup steps and one discarded warmup round.
Timed rounds restart from identical weights, AdamW state, RNG and batches.
Modes override NANOCHAT_MOE_GROUPED, NANOCHAT_MOE_FUSED and NANOCHAT_FUSED_CE.
Graph replay includes copying the next batch and a full optimizer update.
"""
import os
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from nanochat.gpt import GPT, GPTConfig
from nanochat.gpu_profiles import loss, moe


def _configure_mode(model, mode, batch_size, device):
    routed = model.config.experts > 0
    options = SimpleNamespace(
        device_batch_size=batch_size, tune_gemm="off",
        grouped_gemm="on" if routed and mode != "local" else "off",
        moe_fusion="on" if routed and mode in ("fused", "ce", "graph") else "off",
        fused_ce="on" if mode in ("ce", "graph") else "off",
    )
    # Use the same strict availability checks and runtime guards as BASE.
    moe.configure(model, options, profile=None, device=device, distributed=False)
    loss.configure(model, options, device)


def _capture_step(step, sample):
    static = sample.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_loss = step(static)

    def replay(batch):
        static.copy_(batch)
        graph.replay()
        return captured_loss

    return replay


def _measure(model, mode, data, initial, rng, steps, rounds):
    _configure_mode(model, mode, data.size(1), data.device)
    optimizer = mixed_optimizer(model, lr=1e-4)

    def rewind():
        # Preserve live optimizer buffers during rewinds.
        model.load_state_dict(initial)
        for parameter, state in optimizer.state.items():
            if "step" in state:
                state["step"] = 0
            for name in ("exp_avg", "exp_avg_sq", "momentum_buffer", "second_momentum_buffer"):
                if name in state:
                    state[name].zero_()
            if "master_weight" in state:
                state["master_weight"].copy_(parameter.detach())
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])

    def step(batch):
        optimizer.zero_grad(set_to_none=True)
        value = model(batch[:, :-1], targets=batch[:, 1:])
        value.backward()
        optimizer.step()
        return value.detach()

    rewind()
    for batch in data[:5]:
        step(batch)
    run = _capture_step(step, data[0]) if mode == "graph" else step
    samples = []
    peak = 0
    for i in range(rounds):
        if i:
            rewind()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for j in range(steps):
            value = run(data[j % len(data)])
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000 / steps
        if not torch.isfinite(value).item():
            raise FloatingPointError(f"Nonfinite loss for {mode} in round {i}")
        if i:
            samples.append(elapsed)
            peak = max(peak, torch.cuda.max_memory_allocated())
    optimizer.zero_grad(set_to_none=True)
    return samples, peak


def benchmark(experts, k, width):
    modes = (os.getenv("MOE_MODES", "local grouped fused ce graph") if experts
             else os.getenv("DENSE_MODES", "dense ce graph")).split()
    allowed = {"local", "grouped", "fused", "ce", "graph"} if experts else {"dense", "ce", "graph"}
    if not modes or set(modes) - allowed:
        raise ValueError(f"Choose benchmark modes from {sorted(allowed)}")
    bs = int(os.getenv("MOE_BATCH", "2"))
    steps = int(os.getenv("MOE_STEPS", "50"))
    rounds = int(os.getenv("MOE_ROUNDS", "6"))
    if bs < 1 or steps < 1 or rounds < 2:
        raise ValueError("Need positive MOE_BATCH and MOE_STEPS, and MOE_ROUNDS >= 2 including warmup")

    torch.manual_seed(2026)
    cfg = GPTConfig(sequence_len=1024, vocab_size=8192, n_layer=4, n_embd=512,
                    n_head=8, n_kv_head=8, compute_dtype="bfloat16",
                    experts=experts, expert_top_k=k, expert_hidden_dim=width)
    data = torch.randint(8192, (32, bs, 1025), device="cuda")
    with torch.device("cuda"):
        model = GPT(cfg)
        model.init_weights()
    model.configure_attention_backend("cuda", "sdpa")
    initial = {key: value.to("cpu", copy=True) for key, value in model.state_dict().items()}
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    params = sum(p.numel() for p in model.parameters())
    for mode in modes:
        samples, peak = _measure(model, mode, data, initial, rng, steps, rounds)
        ms = median(samples)
        print(mode, experts, k, width, params, round(ms, 2), round(bs*1024000/ms),
              round(peak/2**20),
              [round(t, 2) for t in samples], flush=True)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__)
    print("mode experts k width params ms/step tokens/s peak_MiB samples_ms")
    with torch.cuda.stream(torch.cuda.Stream()):
        cases = [(0, 1, None), (4, 2, 1024), (4, 1, 2048), (4, 2, 2048), (4, 2, 768), (4, 1, 1024)]
        for idx in os.getenv("MOE_CASES", "0 1 2 3").split():
            case = cases[int(idx)]
            benchmark(*case)
