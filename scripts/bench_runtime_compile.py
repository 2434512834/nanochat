"""Representative BF16 full-step torch.compile / graph+compile smoke benchmark."""
import json
import statistics
import time
from pathlib import Path

import torch

from scripts.bench_precision_training import build


def run(graph_mode):
    torch.cuda.synchronize()
    start=time.perf_counter()
    model, optimizer, _, _ = build("bf16")
    model = torch.compile(model, dynamic=False)
    torch.manual_seed(42026)
    tokens = torch.randint(8192, (2, 2049), device="cuda")
    def step():
        optimizer.zero_grad(set_to_none=False)
        loss = model(tokens[:, :-1], targets=tokens[:, 1:])
        loss.backward()
        optimizer.step()
        return loss
    for _ in range(10 if graph_mode else 20):
        step()
    torch.cuda.synchronize()
    if graph_mode:
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss=step()
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize()
        def measured():
            graph.replay()
            return loss
    else:
        measured=step
    events=[torch.cuda.Event(enable_timing=True) for _ in range(31)]
    torch.cuda.synchronize()
    setup_s=time.perf_counter()-start
    wall_start=time.perf_counter()
    events[0].record()
    for event in events[1:]:
        loss=measured()
        event.record()
    torch.cuda.synchronize()
    wall_ms=(time.perf_counter()-wall_start)*1000/30
    return dict(mode="graph+compile" if graph_mode else "compile", setup_s=setup_s,
                wall_step_ms=wall_ms, tokens_s=4096000/wall_ms,
                gpu_step_ms=statistics.median(a.elapsed_time(b) for a,b in zip(events,events[1:])),
                loss_last=float(loss.detach()), pre_measure_updates=20,
                gradients_finite=all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),
                parameters_finite=all(torch.isfinite(p).all().item() for p in model.parameters()))


if __name__=="__main__":
    report=dict(rows=[])
    for graph_mode in (False,True):
        try:
            row=run(graph_mode)
        except Exception as error:
            row=dict(mode="graph+compile" if graph_mode else "compile",status="BLOCKED",
                     reason=f"{type(error).__name__}: {error}")
        report["rows"].append(row)
        Path("outputs/runtime_compile_report.json").write_text(json.dumps(report,indent=2))
        print(row,flush=True)
