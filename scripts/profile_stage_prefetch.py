"""Isolated bounded input timing. CUDA event spans include host launch gaps."""

import json
import os
from time import perf_counter
import torch
from nanochat.stage_prefetch import Matrix, Transfer, batches


def measure(depth, asynchronous):
    os.environ.update(
        NANOCHAT_PREFETCH_BATCHES=str(depth), NANOCHAT_PREFETCH_H2D=str(asynchronous)
    )
    transfer = Transfer("cuda")

    def plans():
        for i in range(96):
            start = perf_counter()
            rows = [list(range(i, i + 1024)) for _ in range(8)]
            yield perf_counter() - start, Matrix(rows)

    # Separate transfers of identical payloads to avoid instrumenting a live trainer.
    host = torch.arange(8192).reshape(8, 1024)
    stream = transfer.stream or torch.cuda.current_stream()
    copies = []
    for _ in range(96):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(stream)
        transfer(host)
        end.record(stream)
        copies.append((begin, end))
    torch.cuda.synchronize()
    wait = []
    cpu = 0.0
    stats = {}
    source = batches(plans(), "cuda", stats=stats)
    totals = []
    try:
        for i in range(96):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            if i == 16:
                stats.clear()
            start.record()
            seconds, x = next(source)
            end.record()
            totals.append(x.sum())
            if i >= 16:
                cpu += seconds
                wait.append((start, end))
    finally:
        source.close()
    torch.cuda.synchronize()
    assert torch.stack(totals).tolist() == [(i + 511.5) * 8192 for i in range(96)]

    def mean(pairs):
        return sum(a.elapsed_time(b) for a, b in pairs) / len(pairs)

    return dict(
        plan_ms=cpu * 1000 / 80,
        host_wait_ms=stats["consumer_wait_s"] * 1000 / 80,
        input_gap_ms=mean(wait),
        transfer_span_ms=mean(copies[16:]),
    )


if __name__ == "__main__":
    print(json.dumps({"A": measure(0, 0), "B": measure(2, 0), "C": measure(2, 1)}))
