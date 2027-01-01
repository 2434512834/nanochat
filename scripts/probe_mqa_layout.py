"""Isolate SDPA dispatch for one KV head without changing the training model."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F

from scripts.bench_attention import build_case, measure
from scripts.bench_full_sequence import gradient


def run():
    model, _, train, _ = build_case("gdp+sparse-mqa", 2048)
    for block in model.transformer.h:
        block.attn.full_sequence_backend = "fla"
    original = F.scaled_dot_product_attention
    results = []
    for mode in ("native", "expand", "contiguous", "native"):
        def call(q, k, v, **kwargs):
            assert q.size(1) == 8 and k.size(1) == 1
            if mode != "native":
                k, v = k.expand_as(q), v.expand_as(q)
                if mode == "contiguous":
                    k, v = k.contiguous(), v.contiguous()
            return original(q, k, v, **kwargs)

        with patch.object(F, "scaled_dot_product_attention", call):
            loss = train().item()
            grad = gradient(model)
            if not results:
                ref = grad
            cosine = F.cosine_similarity(grad, ref, dim=0).item()
            stats = measure(train, 9)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                captured = train()

            def replay():
                graph.replay()
                return captured

            graph_stats = measure(replay, 12)
            result = dict(mode=mode, loss=loss, grad_cos=cosine, eager=stats,
                          graph_ms=graph_stats["ms"], graph_samples=graph_stats["samples_ms"])
            print(mode, loss, cosine, stats["ms"], stats["peak_MiB"], graph_stats["ms"], flush=True)
            results.append(result)
            del replay
            graph = captured = None
    output = Path("outputs/mqa_layout_probe.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
