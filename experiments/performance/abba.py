"""Isolated full-update ABBA experiment for attention execution paths.

Run from the repository root: python -m experiments.performance.abba
"""
import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

import torch

from scripts.bench_attention import build_case


def one(label, warmup, steps):
    gc.collect()
    torch.cuda.empty_cache()
    model, tokens, _, meta = build_case("gdn+qsa", 2048)
    for layer in model.transformer.h:
        layer.attn.full_sequence_backend = "fla" if label == "optimized" else None
        layer.attn.local_4060_kernels = label == "optimized"
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)

    def step(events=None):
        optimizer.zero_grad(set_to_none=True)
        if events: events[0].record()
        loss = model(tokens[:, :2048], targets=tokens[:, 1:2049])
        if events: events[1].record()
        loss.backward()
        if events: events[2].record()
        optimizer.step()
        if events: events[3].record()
        return loss.detach()

    # Step one is used only for matched numerical comparison.
    first_loss = float(step())
    gradient = torch.cat([p.grad.detach().float().flatten() for p in model.parameters()
                          if p.grad is not None]).cpu()
    parameters = torch.cat([p.detach().float().flatten() for p in model.parameters()]).cpu()
    for _ in range(warmup - 1):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    event_rows = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(steps)]
    wall_start = time.perf_counter()
    losses = [step(events) for events in event_rows]
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1000 / steps
    stages = [[events[i].elapsed_time(events[i + 1]) for i in range(3)] for events in event_rows]
    total_gpu = [sum(row) for row in stages]
    row = dict(label=label, params=meta["params"], first_loss=first_loss,
               last_loss=float(losses[-1]), wall_step_ms=wall_ms, tokens_s=4096000 / wall_ms,
               gpu_p50_ms=statistics.median(total_gpu), gpu_p95_ms=sorted(total_gpu)[math.ceil(.95*steps)-1],
               stage_ms=dict(forward=statistics.median(x[0] for x in stages),
                             backward=statistics.median(x[1] for x in stages),
                             optimizer=statistics.median(x[2] for x in stages)),
               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
               loss_finite=all(torch.isfinite(x).item() for x in losses),
               gradients_finite=all(p.grad is None or torch.isfinite(p.grad).all().item()
                                    for p in model.parameters()),
               parameters_finite=all(torch.isfinite(p).all().item() for p in model.parameters()),
               samples_gpu_ms=total_gpu)
    return row, gradient, parameters


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--summarize-existing", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("outputs/performance_audit/gdn_qsa_abba.json"))
    args=parser.parse_args()
    if args.rounds<3 or args.warmup<5 or args.steps<20:
        parser.error("Requires at least 3 ABBA rounds, 5 warmup steps, and 20 measured steps")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.summarize_existing:
        report=json.loads(args.out.read_text())
    else:
        report=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                    config=vars(args)|{"out":str(args.out)},rows=[])
        reference=None
        for label in "abba"*args.rounds:
            row, gradient, parameters=one("default" if label=="a" else "optimized",args.warmup,args.steps)
            if reference is None:
                reference=(row["first_loss"],gradient,parameters)
            row["vs_default"]={
                "loss_abs":abs(row["first_loss"]-reference[0]),
                "gradient_max_abs":(gradient-reference[1]).abs().max().item(),
                "gradient_rel_l2":((gradient-reference[1]).norm()/reference[1].norm()).item(),
                "gradient_cosine":torch.nn.functional.cosine_similarity(
                    gradient.double(),reference[1].double(),dim=0).item(),
                "parameter_after_first_max_abs":(parameters-reference[2]).abs().max().item()}
            report["rows"].append(row)
            args.out.write_text(json.dumps(report,indent=2,default=str,allow_nan=False))
            print(row["label"],round(row["tokens_s"]),row["vs_default"]["gradient_cosine"],flush=True)
    grouped={key:[r["wall_step_ms"] for r in report["rows"] if r["label"]==key]
             for key in ("default", "optimized")}
    report["summary"]={key:dict(wall_ms_median=statistics.median(values),
                                 wall_ms_cv_pct=statistics.pstdev(values)/statistics.mean(values)*100,
                                 tokens_s=4096000/statistics.median(values)) for key,values in grouped.items()}
    report["summary"]["gain_pct"]=(report["summary"]["optimized"]["tokens_s"]/
                                     report["summary"]["default"]["tokens_s"]-1)*100
    args.out.write_text(json.dumps(report,indent=2,default=str,allow_nan=False))


if __name__=="__main__":
    main()
