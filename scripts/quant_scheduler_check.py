"""Exercise slot reuse and cache gather/scatter on a native GPT checkpoint."""

import argparse
import json
import time
from pathlib import Path
import torch
from nanochat.engine import Engine
from nanochat.continuous_batch import ContinuousBatch
from nanochat.quantization import QuantizationConfig
from nanochat.quantization.linear import convert
from scripts.quantize import source


@torch.inference_mode()
def trial(engine, kind, batch, repeats, requests):
    queue = ContinuousBatch(
        engine,
        batch,
        max_pending=requests,
        prefill_chunk_size=4,
        kv_dtype=kind,
        pool_bytes=2**24,
        cache_budget=2**27,
    )

    def wave(n):
        keys = [
            queue.submit(
                [12 + i % 8, 21, 36, 7, 18, 5, 14, 28][: 7 + i % 2],
                3 + i % 3,
                temperature=0,
            )
            for i in range(n)
        ]
        replies = {key: [] for key in keys}
        while queue.active or queue.pending:
            for event in queue.tick():
                replies[event.request_id].append(event.token_id)
        errors = queue.take_errors()
        if errors or not all(replies.values()):
            raise RuntimeError(str(errors))
        return list(replies.values())

    expected = wave(requests)
    allocations = []
    torch.cuda.synchronize()
    start = time.monotonic()
    for _ in range(repeats):
        if wave(requests) != expected:
            raise ValueError("Cross-wave cache contamination")
        allocations.append(torch.cuda.memory_allocated())
    torch.cuda.synchronize()
    return dict(
        kind=kind,
        batch=batch,
        repeats=repeats,
        replies=expected,
        requests=requests,
        requests_s=requests * repeats / (time.monotonic() - start),
        pool=queue.pooled_bytes,
        allocated=allocations,
        **queue.stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    c = QuantizationConfig(
        enabled=True,
        method="rtn",
        compute_dtype="bfloat16",
        weight_dtype="int4",
        backend="fused",
    )
    model, tok, _ = source(args, c)
    convert(model, c)
    engine = Engine(model, tok)
    for kind in ("none", "int8", "int4", "e4m3"):
        serial = None
        for n in (1, 2, 4, 8, 16, 32):
            result = trial(engine, kind, n, 4, 32)
            if n == 1:
                serial = result["replies"]
            if serial != result["replies"]:
                raise ValueError("Batch order changed outputs")
            print(json.dumps(result), flush=True)
