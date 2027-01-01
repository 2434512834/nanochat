"""Profile the full-sequence BF16 paths with CUDA graph events and Kineto."""
import gc
import json
import statistics
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

import torch
import torch.nn.functional as F
from nanochat.attention import RECURRENT
from nanochat.attention import dsa, qsa, csa2, fla_train
from scripts.bench_attention import build_case


def profile(name):
    model, ids, train, base = build_case(name, 2048)
    if name == "gqa-2":
        model.configure_attention_backend("cuda", "fa2")
    for block in model.transformer.h:
        block.attn.full_sequence_backend = "fla" if name in RECURRENT or name == "gdn+qsa" else "torch"
    for _ in range(3):
        train()
    torch.cuda.synchronize()
    # Only count self time on CPU-side operators to avoid double counting child kernels.
    with torch.profiler.profile() as prof:
        train()
        torch.cuda.synchronize()
    ops = Counter()
    for op in prof.key_averages():
        if op.device_type == torch.autograd.DeviceType.CPU and op.self_device_time_total:
            ops[op.key] += round(op.self_device_time_total / 1000, 5)
    del prof

    events = {}
    def mark(label):
        event = torch.cuda.Event(enable_timing=True, external=True)
        event.record()
        events[label] = event

    def hooks(a, label):
        a.register_forward_pre_hook(lambda *_: mark(label + ".fw.start"))
        a.register_forward_hook(lambda *_: mark(label + ".fw.end"))
        a.register_full_backward_pre_hook(lambda *_: mark(label + ".bw.start"))
        a.register_full_backward_hook(lambda *_: mark(label + ".bw.end"))

    def timed(func, label):
        def wrap(*args, **kwargs):
            prefix = label + str(len(events))
            mark(prefix + ".start")
            result = func(*args, **kwargs)
            mark(prefix + ".end")
            return result
        return wrap

    for i, block in enumerate(model.transformer.h):
        hooks(block.attn, str(i) + "." + type(block.attn).__name__)
    graph = torch.cuda.CUDAGraph()
    with ExitStack() as stack:
        for module, attr, label in [(dsa, "stable_indices", "sort"), (qsa, "stable_indices", "sort"),
                                    (csa2, "stable_indices", "sort"), (F, "scaled_dot_product_attention", "sdpa"),
                                    (dsa.DeepSeekSparseAttention, "_scores", "scores"),
                                    (qsa.QwenSparseAttention, "_mask", "qsa_mask"),
                                    (fla_train, "fla_delta", "fla")]:
            stack.enter_context(patch.object(module, attr, timed(getattr(module, attr), label)))
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            model.zero_grad(set_to_none=True)
            mark("step.start")
            mark("forward.start")
            loss = model(ids[:, :2048], targets=ids[:, 1:2049])
            mark("forward.end")
            mark("backward.start")
            loss.backward()
            mark("backward.end")
            mark("step.end")
    samples = []
    for i in range(10):
        graph.replay()
        torch.cuda.synchronize()
        if i >= 3:
            samples.append({key[:-6]: start.elapsed_time(events[key[:-6] + ".end"])
                            for key, start in events.items() if key.endswith(".start")})
    med = {key: round(statistics.median(s[key] for s in samples), 4) for key in samples[0]}
    print(name, med, flush=True)
    print(ops.most_common(6), flush=True)
    return dict(**base, timing_ms=med, operator_ms=ops)


if __name__ == "__main__":
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in ["gqa-2", "gdp+sparse-mqa", "gdp", "dsa", "kda+dsa", "gated-dsa+indexcache",
                     "csa2", "gdn+qsa", "kda+gated-mla"]:
            gc.collect()
            torch.cuda.empty_cache()
            rows.append(profile(name))
            output = Path("outputs/attention_profile_4060ti.json")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(rows, indent=2))
