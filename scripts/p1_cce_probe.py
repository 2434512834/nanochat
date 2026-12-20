"""Compare native Softcap CE and optional Apple CCE on the P0 head geometry."""

import torch
from cut_cross_entropy import linear_cross_entropy

from nanochat.training_routes.softcap_ce import softcap_ce


def measure(loss, states, weight):
    for _ in range(10):
        torch.autograd.grad(loss(), (states, weight))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        torch.autograd.grad(loss(), (states, weight))
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / 100, (torch.cuda.max_memory_allocated() - initial) / 2**20


def main():
    torch.manual_seed(42)
    for dtype in (torch.bfloat16, torch.float16):
        states = torch.randn(512, 256, device="cuda", dtype=dtype, requires_grad=True)
        weight = torch.randn(8192, 256, device="cuda", requires_grad=True)
        labels = torch.arange(512, device="cuda")
        labels[::3] = -1

        def native():
            return softcap_ce(states @ weight.to(dtype).T, labels, "mean")

        def apple():
            return linear_cross_entropy(states, weight.to(dtype), labels, softcap=15.0,
                                        ignore_index=-1, filter_eps=None)

        for name, loss in (("native", native), ("apple", apple), ("apple", apple), ("native", native)):
            ms, mib = measure(loss, states, weight)
            print(f"{dtype} {name} ms={ms:.3f} peak_delta_mib={mib:.2f}", flush=True)


if __name__ == "__main__":
    main()
