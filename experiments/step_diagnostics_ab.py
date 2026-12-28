"""Compare full optimizer steps under identical input, initialization and optimizer."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.update_diagnostics import capture_update_probe, summarize_update_probe


def digest(values):
    result = hashlib.sha256()
    for value in values:
        result.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return result.hexdigest()


def run(device, mode, steps, seed):
    torch.manual_seed(seed)
    cfg = GPTConfig(n_layer=2, n_head=2, n_kv_head=2, n_embd=64, sequence_len=64, vocab_size=512,
                    compute_dtype="float32", embedding_precision="C", ffn_activation="swiglu")
    model = GPT(cfg).to(device)
    model.init_weights()
    model.configure_attention_backend(device, "sdpa")
    params = list(model.parameters())
    optimizer = model.setup_optimizer(unembedding_lr=.001, embedding_lr=.001,
                                      matrix_lr=.001, scalar_lr=.001)
    assert {id(p) for g in optimizer.param_groups for p in g["params"]} == {id(p) for p in model.parameters()}
    data = torch.randint(0, 512, (steps+10, 8, 65), device=device)
    losses = []
    diagnostics = []
    initial = digest(model.parameters())
    for step, ids in enumerate(data):
        if step == 10:
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start, cpu = time.perf_counter(), time.process_time()
        optimizer.zero_grad(set_to_none=True)
        loss = model(ids[:, :-1].contiguous(), ids[:, 1:].contiguous())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        if mode != "off":
            probe = capture_update_probe(optimizer)
        optimizer.step()
        if mode == "serial":
            norms = []
            for _, _, parameter, before in probe:
                after = parameter.detach().reshape(-1)[:before.numel()].float()
                norms.append((torch.linalg.vector_norm(before).item(), torch.linalg.vector_norm(after-before).item()))
            diagnostics.append(norms)
        elif mode == "batch":
            summary = summarize_update_probe(probe)
            assert summary["all_finite"]
            diagnostics.append([(g["parameter_norm"], g["update_norm"]) for g in summary["groups"]])
        losses.append(loss.detach())
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    cpu_used = time.process_time()-cpu
    final = digest(model.parameters())
    assert initial != final and torch.isfinite(torch.stack(losses)).all()
    return dict(mode=mode, seed=seed, seconds=elapsed, tokens_s=steps*512/elapsed,
                cpu_pct=100*cpu_used/elapsed,
                peak=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                loss=losses[-1].item(), losses=digest(losses), params=final, initial=initial,
                gradient=digest(p.grad for p in model.parameters() if p.grad is not None),
                norms=hashlib.sha256(json.dumps(diagnostics).encode()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    modes = ["off", "serial", "batch"]
    runs = []
    for i in range(6):
        order = modes[i%3:]+modes[:i%3]
        if i >= 3:
            order.reverse()
        paired = {m: run(args.device, m, 100, 42+i) for m in order}
        for name in ("losses", "gradient", "initial", "params"):
            assert len({r[name] for r in paired.values()}) == 1
        assert paired["serial"]["norms"] == paired["batch"]["norms"]
        runs.append(paired)
    with args.output.open("x") as f:
        json.dump(dict(device=args.device, runs=runs,
                       median={m: statistics.median(r[m]["tokens_s"] for r in runs) for m in modes}), f)
