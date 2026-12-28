"""Paired QSA local-kernel A/B with full optimizer updates."""
import json
import statistics
import time
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from scripts.bench_attention import build_case


def trial(fast, steps=30):
    model, _, train, _ = build_case("gdn+qsa", 2048)
    for block in model.transformer.h:
        block.attn.full_sequence_backend = "fla"
        block.attn.fast_full = True
        block.attn.local_4060_kernels = fast
    opt = mixed_optimizer(model, lr=3e-4)
    def step():
        loss = train()
        opt.step()
        return loss.detach()
    first_loss = float(step())
    grad = torch.cat([p.grad.detach().float().flatten() for p in model.parameters() if p.grad is not None]).cpu()
    params = torch.cat([p.detach().float().flatten() for p in model.parameters()]).cpu()
    for _ in range(10):
        step()
    torch.cuda.synchronize()
    times=[]
    for _ in range(steps):
        start=time.perf_counter()
        step()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
    return dict(fast=fast, first_loss=first_loss, grad=grad, params=params,
                median_ms=statistics.median(times), tps=4096000/statistics.median(times), samples_ms=times)


if __name__ == "__main__":
    a,b=trial(False),trial(True)
    report=dict(baseline={k:v for k,v in a.items() if k not in ("grad","params")},
                optimized={k:v for k,v in b.items() if k not in ("grad","params")},
                loss_abs=abs(a["first_loss"]-b["first_loss"]),
                grad_max_abs=(a["grad"]-b["grad"]).abs().max().item(),
                update_max_abs=(a["params"]-b["params"]).abs().max().item())
    report["speedup_pct"]=(b["tps"]/a["tps"]-1)*100
    Path("outputs/qsa_local_ab.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ("baseline","optimized")},indent=2))
