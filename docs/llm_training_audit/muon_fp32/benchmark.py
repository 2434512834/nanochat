"""Run against a trusted local snapshot of nanochat/optim.py passed as argv[1]."""
import importlib.util
import statistics
import sys

import torch

import nanochat.optim as current


def run(module, chunk, label):
    torch.manual_seed(42)
    params = [torch.nn.Parameter(torch.randn(512, 512, device="cuda") * .01) for _ in range(16)]
    opt = module.MuonAdamW([dict(kind="muon", params=params, lr=.02, momentum=.95,
                               ns_steps=5, beta2=.9, weight_decay=.1, use_bf16=False)])
    opt.muon_update_chunk = chunk
    for p in params:
        p.grad = torch.randn_like(p) * .001
    for _ in range(5):
        opt.step()
    torch.cuda.synchronize()
    times = []
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for _ in range(20):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        opt.step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    print(label, chunk, statistics.median(times), (torch.cuda.max_memory_allocated() - base) / 2**20)
    return torch.stack(params).detach().cpu()


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("baseline", sys.argv[1])
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    arms = [("old", baseline), ("new", current)]
    for _ in range(3):
        for tag, implementation in arms:
            x, y = [run(implementation, size, tag) for size in (0, 4)]
            print(tag, "max diff", (x - y).abs().max().item())
        arms.reverse()
