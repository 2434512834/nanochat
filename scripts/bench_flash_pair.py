"""Interleaved CUDA-graph timings on identical BF16 tensors for external FA2 and FA3."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch

from nanochat.flash_attention import flash_attn_func, flash_attn_with_kvcache, resolve_attention_backend
from nanochat.gpt import GPT, GPTConfig
from scripts.verify_flash import verify
from experiments.summarize_flash_pair import PAIR_SEED, REPLAY_COUNTS, formal_rounds


def capture(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()
    graph.replay()
    return graph, result


def measure(functions, rounds, repeats):
    captured, peaks = [], {}
    # Inputs, model weights and preallocated KV buffers are already resident.
    # Report additional PyTorch allocator demand, excluding the other graph.
    for name, fn in zip(("fa2", "fa3"), functions, strict=True):
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        captured.append(capture(fn))
        torch.cuda.synchronize()
        peaks[name] = torch.cuda.max_memory_allocated() - baseline
    errors = []
    for a, b in zip(captured[0][1], captured[1][1], strict=True):
        err = (a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-8)
        if not torch.isfinite(err) or err.item() > 0.03:
            raise RuntimeError(f"FA2 and FA3 disagree, relative L2 {err.item()}")
        errors.append(err.item())
    for _ in range(5):
        for graph, _ in captured:
            graph.replay()
    torch.cuda.synchronize()
    times = [[], []]
    for i in range(rounds):
        for j in (i % 2, 1 - i % 2):
            graph = captured[j][0]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            end.synchronize()
            times[j].append(start.elapsed_time(end) / repeats)
    left, right = map(median, times)
    return dict(fa2_ms=left, fa3_ms=right, fa3_speedup_pct=(left / right - 1) * 100,
                fa3_wins=sum(a > b for a, b in zip(*times)), repeats=repeats,
                peak_extra_allocated_bytes=peaks, relative_l2=errors,
                samples_ms=dict(fa2=times[0], fa3=times[1]))


def attention_pair(batch, length, heads, kv_heads, dim, backends, rounds):
    def rand(n):
        return torch.randn(batch, length, n, dim, device="cuda", dtype=torch.bfloat16)

    q, k, v, dy = (rand(n) for n in (heads, kv_heads, kv_heads, heads))
    inputs = tuple(x.detach().requires_grad_() for x in (q, k, v))
    for phase in ("train", "prefill", "decode"):
        def task(backend):
            if phase == "train":
                def step():
                    out = flash_attn_func(*inputs, causal=True, backend=backend)
                    return (out, *torch.autograd.grad(out, inputs, dy))
                return step
            # Each replay overwrites the same positions, preserving the fixed prefix.
            pos = length - 1 if phase == "decode" else 0
            kc, vc = k.clone(), v.clone()
            lengths = torch.full((batch,), pos, device="cuda", dtype=torch.int32)
            return lambda: (flash_attn_with_kvcache(
                q[:, pos:], kc, vc, k=k[:, pos:], v=v[:, pos:], cache_seqlens=lengths,
                causal=True, backend=backend, _validated_pos=pos),)

        repeats = REPLAY_COUNTS[f"{phase}_{length}"]
        yield dict(phase=phase, batch=batch, length=length, heads=heads, kv_heads=kv_heads, head_dim=dim,
                   **measure([task(b) for b in backends], rounds, repeats))


def gpt_pair(rounds):
    cfg = GPTConfig(sequence_len=2048, vocab_size=512, n_layer=6, n_embd=768, n_head=12,
                    n_kv_head=2, window_pattern="L", compute_dtype="bfloat16", embedding_precision="C")
    model = GPT(cfg).cuda()
    model.init_weights()
    model.fused_softcap_ce = False
    # Activate both branches so gradients pass through the attention matrices.
    for block in model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=0.01)
        torch.nn.init.normal_(block.mlp.c_proj.weight, std=0.01)
    ids = torch.randint(cfg.vocab_size, (1, 2049), device="cuda")
    params = tuple(model.parameters())
    embedding_index = next(i for i, p in enumerate(params) if p is model.transformer.wte.weight)

    def step(name):
        def run():
            if model.configure_attention_backend("cuda", name) != name:
                raise RuntimeError(f"GPT did not select {name}")
            loss = model(ids[:, :-1], targets=ids[:, 1:])
            gradients = torch.autograd.grad(loss, params, allow_unused=True)
            return loss, gradients[embedding_index]
        return run
    return dict(phase="gpt_forward_backward", length=2048, batch=1, layers=6, width=768, vocab=512,
                heads=12, kv_heads=2, head_dim=64,
                **measure([step(k) for k in ("fa2", "fa3")], rounds, REPLAY_COUNTS["gpt_forward_backward_2048"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    if args.rounds is None:
        args.rounds = 68 if args.formal else 12
    if args.rounds < 4 or args.rounds % 2:
        parser.error("Use an even number of rounds >= 4")
    if args.formal:
        try:
            formal_rounds(args.rounds, min(REPLAY_COUNTS.values()))
        except ValueError as error:
            parser.error(str(error))
    with args.output.open("x", encoding="utf-8") as f, torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(PAIR_SEED)
        names = ("fa2", "fa3")
        checks = [verify(k) for k in names]
        print(json.dumps(dict(seed=PAIR_SEED, rounds=args.rounds, verification=checks,
                              measurement_mode="formal" if args.formal else "exploratory"), allow_nan=False),
              file=f, flush=True)
        backends = [resolve_attention_backend("cuda", torch.bfloat16, 64, k) for k in names]

        def record(row):
            tokens = row["batch"] * (1 if row["phase"] == "decode" else row["length"])
            row["tokens_per_second"] = {k: tokens * 1000 / row[k + "_ms"] for k in names}
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(row["phase"], row["length"], row["fa3_speedup_pct"], flush=True)

        for length in (512, 2048, 12288):
            for row in attention_pair(1, length, 12, 2, 64, backends, args.rounds):
                record(row)
        record(gpt_pair(args.rounds))


if __name__ == "__main__":
    main()
