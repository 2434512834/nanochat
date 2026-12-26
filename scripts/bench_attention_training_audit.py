"""Full-step attention A/B with CUDA Event stage timing."""
import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

import torch

from nanochat.attention import RECURRENT, VENDORS
from scripts.bench_attention import build_case


def run(name, optimized, warmup, steps):
    gc.collect()
    torch.cuda.empty_cache()
    model, tokens, _, base = build_case(name, 2048)
    name = base["name"]
    backend = "sdpa"
    if name in ("mha", "gqa-2", "gqa-4", "mla"):
        model.configure_attention_backend("cuda", "fa2")
        backend = "fa2"
    elif optimized:
        backend = "fla" if name in (*RECURRENT, "gdn+qsa") else "torch"
        for block in model.transformer.h:
            block.attn.full_sequence_backend = backend
            block.attn.local_4060_kernels = True
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True, capturable=True)
    def step(events=None):
        opt.zero_grad(set_to_none=True)
        if events: events[0].record()
        loss = model(tokens[:, :2048], targets=tokens[:, 1:2049])
        if events: events[1].record()
        loss.backward()
        if events: events[2].record()
        opt.step()
        if events: events[3].record()
        return loss.detach()
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples=[]
    losses=[]
    wall_start=time.perf_counter()
    for _ in range(steps):
        events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
        loss=step(events)
        events[-1].synchronize()
        samples.append([events[i].elapsed_time(events[i+1]) for i in range(3)])
        losses.append(float(loss))
    wall_ms=(time.perf_counter()-wall_start)*1000/steps
    columns=list(zip(*samples))
    gpu_steps=[sum(x) for x in samples]
    return dict(**base, optimized=optimized, backend=backend, warmup=warmup, steps=steps,
                stage=dict(forward_ms=statistics.median(columns[0]),
                           backward_ms=statistics.median(columns[1]), reduction_ms=0.,
                           optimizer_ms=statistics.median(columns[2])),
                gpu_step_ms=statistics.median(gpu_steps), wall_step_ms=wall_ms,
                tokens_s=4096000/wall_ms, samples_gpu_ms=gpu_steps,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                loss_first=losses[0], loss_last=losses[-1],
                loss_finite=all(math.isfinite(x) for x in losses),
                gradients_finite=all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
                parameters_finite=all(torch.isfinite(p).all().item() for p in model.parameters()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--warmup",type=int,default=10)
    parser.add_argument("--steps",type=int,default=30)
    parser.add_argument("--out",type=Path,default=Path("outputs/attention_performance_report.json"))
    args=parser.parse_args()
    if args.warmup<10 or args.steps<30:
        parser.error("Requires at least 10 warmup and 30 measured steps")
    names=("mha","gqa-2","gqa-4","mla",*VENDORS)
    report=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                batch=2,sequence=2048,layers=4,width=512,vocab=8192,rows=[])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for name in names:
        for optimized in ((False,True) if name in VENDORS else (True,)):
            try:
                row=run(name,optimized,args.warmup,args.steps)
            except Exception as error:
                row=dict(name=name,optimized=optimized,status="BLOCKED",
                         reason=f"{type(error).__name__}: {error}")
            report["rows"].append(row)
            args.out.write_text(json.dumps(report,indent=2,allow_nan=False))
            print(name,optimized,round(row.get("tokens_s",0)),row.get("status","OK"),flush=True)


if __name__=="__main__":
    main()
