"""WSL CUDA benchmark for exact GQA-2 prefix attention. Requires flash-attn 2.8.3."""
import json
import random
import statistics
import time
from pathlib import Path
from types import MethodType

import torch
import flash_attn
from flash_attn import flash_attn_func
from nanochat.attention.fa2_train import PrefixForward

from scripts.bench_attention import build_case
from scripts.bench_train_segments import query_chunks


def fa_forward(self, x, cos_sin, window_size, kv_cache, attention_backend=None,
               document_mask=None, *, _validated_pos=None):
    assert kv_cache is None and document_mask is None and window_size[0] >= x.size(1) - 1
    q, k, v = self.project(x, cos_sin)
    n = self.query_stride
    if self.merged:
        y = PrefixForward.apply(q, k, v, n)
    elif n == x.size(1):
        y = flash_attn_func(q, k, v, causal=True)
    else:
        y = torch.cat([flash_attn_func(q[:, i:i+n], k[:, :i+n], v[:, :i+n], causal=True)
                       for i in range(0, x.size(1), n)], 1)
    return self.c_proj(y.reshape_as(x))


def gradients(model):
    return torch.cat([p.grad.detach().float().flatten() for layer in model.transformer.h
                      for p in layer.attn.parameters()])


def measure(fn, steps=12):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(steps):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return dict(ms=samples, tps=4096000 / statistics.median(samples))


def graph_time(train):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss = train()
    stats = measure(graph.replay)
    return stats, loss.item()


def run():
    model, _, train, _ = build_case("gqa-2", 2048)
    rows = []
    modes = [("sdpa", 2048), ("sdpa", 64), ("sdpa", 256), ("fa2", 2048)]
    modes += [(backend, n) for backend in ("fa2", "merged") for n in (64, 256, 512, 1024)]
    repeat_modes = [case for case in modes if case[0] != "sdpa" or case[1] == 2048]
    shuffled = repeat_modes.copy()
    random.Random(42).shuffle(shuffled)
    cases = [(i, mode, size) for i, sequence in enumerate(
        (modes, list(reversed(repeat_modes)), shuffled), 1) for mode, size in sequence]
    for trial, backend, n in cases:
        for block in model.transformer.h:
            a = block.attn
            a.query_stride = n
            a.merged = backend == "merged"
            if backend == "sdpa" and n == 2048:
                a.__dict__.pop("forward", None)
            else:
                a.forward = MethodType(query_chunks if backend == "sdpa" else fa_forward, a)
        loss = train().item()
        grad = gradients(model)
        if not rows:
            ref, ref_loss = grad, loss
        sim = torch.nn.functional.cosine_similarity(ref, grad, dim=0).item()
        assert abs(loss - ref_loss) < 0.001 and sim > 0.999, (backend, n, loss, sim)
        eager = measure(train)
        graph, replay_loss = graph_time(train)
        replay_sim = torch.nn.functional.cosine_similarity(ref, gradients(model), dim=0).item()
        assert abs(replay_loss - ref_loss) < 0.001 and replay_sim > 0.999
        rows.append(dict(trial=trial, mode=backend, stride=n, loss=loss, cosine=sim, graph_cosine=replay_sim,
                         eager=eager, graph=graph))
        print(backend, n, round(eager["tps"]), round(graph["tps"]), sim, flush=True)
        report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      flash_attn=flash_attn.__version__, rows=rows)
        Path("docs/gqa_prefix_gpu.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
