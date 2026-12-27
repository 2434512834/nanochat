"""WSL: python -m experiments.performance.completion_ab > results.jsonl"""
import gc
import json
import statistics
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.stage_objectives import completion_logps
from nanochat.training_routes.objectives import make_objective
from nanochat.training_routes.stage_optimizer import make_optimizer


def original(logits, targets, *, flat_ce=False):
    if flat_ce:
        raise ValueError("The legacy completion objective requires flat_ce=False")
    return -F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none").sum(dim=1)


def run(mode, path, dtype, steps):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(77)
    cfg = GPTConfig(sequence_len=512, vocab_size=16384, n_layer=2, n_head=4, n_kv_head=2,
                    n_embd=256, window_pattern="L", embedding_precision="C", compute_dtype=dtype)
    def create():
        m = GPT(cfg).cuda()
        m.init_weights()
        assert m.configure_attention_backend("cuda", "sdpa") == "sdpa"
        return m
    model, ref = create(), create().eval().requires_grad_(False)
    if mode == "dpo":
        ref.load_state_dict(model.state_dict())
    args = SimpleNamespace(optimizer="adamw", lr=1e-5, preference="dpo", beta=.1, simpo_margin=.5,
                           kd_loss="forward", temperature=2., soft_weight=.5, skip_prompt_logits=mode=="dpo" and path=="suffix",
                           kd_active_only=mode=="distill" and path=="active")
    optimizer = make_optimizer(model, args)
    objective = make_objective(mode, model, ref, args, "cuda")
    prefix = torch.randint(cfg.vocab_size, (448,)).tolist()
    example = []
    for _ in range(2 if mode == "dpo" else 1):
        suffix = torch.randint(cfg.vocab_size, (65,)).tolist()
        suffix[0] = 1
        example.append((prefix + suffix[:-1], [-100]*448 + suffix[1:]))
    prepared = [(torch.tensor([x], device="cuda"), torch.tensor([y], device="cuda")) for x,y in example]

    def update():
        optimizer.zero_grad(set_to_none=True)
        loss, _ = objective(example, prepared)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        return loss.detach(), norm
    with patch("nanochat.training_routes.objectives.completion_logps",
               original if path == "legacy" else completion_logps):
        start_weight = model.lm_head.weight.detach().cpu()
        first = update()
        grads = [p.grad.cpu() for p in model.parameters() if p.grad is not None]
        for _ in range(4):
            update()
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
        try:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t, c = time.perf_counter(), time.process_time()
            a.record()
            for _ in range(steps):
                last = update()
            b.record()
            b.synchronize()
            elapsed, cpu = time.perf_counter()-t, time.process_time()-c
            peak = torch.cuda.max_memory_allocated()/2**20
        finally:
            monitor.terminate()
            values = [int(v) for v in monitor.communicate()[0].split() if v.isdigit()]
    gen = list(model.eval().generate(prefix[:8], max_tokens=8, temperature=0))
    params = [p.detach().cpu() for p in model.parameters()]
    moments = [v.cpu() for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v)]
    assert all(t.isfinite().all() for t in grads+params+moments)
    result = dict(mode=mode, path=path, dtype=dtype, steps=steps, gpu_ms=a.elapsed_time(b)/steps,
                  wall_s=elapsed, supervised_tps=steps*64*len(example)/elapsed, peak_MiB=peak,
                  cpu_pct=100*cpu/elapsed, gpu_pct=statistics.mean(values) if values else None,
                  samples=len(values), first=float(first[0]), norm=float(first[1]), final=float(last[0]),
                  head_update=float((model.lm_head.weight.detach().cpu()-start_weight).norm()), generated=gen)
    return result, [grads, params, moments]


if __name__ == "__main__":
    for mode in ("dpo", "distill"):
        for dtype in ("float32", "bfloat16"):
            paths = ["legacy", "default", "suffix"] if mode=="dpo" else ["default", "active"]
            for cycle in range(3):
                for path in paths if cycle != 1 else reversed(paths):
                    row, tensors = run(mode, path, dtype, 40)
                    if cycle == 0 and path == paths[0]:
                        baseline = tensors
                    for name, x, y in zip(("grad", "param", "adam"), tensors, baseline, strict=True):
                        row[name+"_max_abs"] = max(float((a-b).abs().max()) for a,b in zip(x,y,strict=True))
                    print(json.dumps(row, allow_nan=False), flush=True)
