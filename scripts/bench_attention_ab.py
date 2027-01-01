"""Matched whole-sequence forward/backward comparison, on one model per pair."""
import gc
import json
from pathlib import Path

import torch
from nanochat.attention import RECURRENT
from scripts.bench_attention import build_case, measure
from scripts.bench_full_sequence import gradient


def run(name):
    model, _, train, base = build_case(name, 2048)
    name = base["name"]
    if name == "gqa-2":
        model.configure_attention_backend("cuda", "fa2")
    for block in model.transformer.h:
        block.attn.full_sequence_backend = "fla" if name in RECURRENT or name == "gdn+qsa" else "torch"

    ref = None
    rows = []
    for fast in ([False] if name == "gqa-2" else [False, True]):
        for block in model.transformer.h:
            block.attn.fast_full = fast
        loss = train().item()
        grad = gradient(model)
        if ref is None:
            ref = loss, grad
        cosine = torch.nn.functional.cosine_similarity(grad, ref[1], dim=0).item()
        error = ((grad-ref[1]).norm()/ref[1].norm()).item()
        assert abs(loss-ref[0]) < .001 and cosine > .99, (name, loss, ref[0], cosine)
        eager = measure(train, 9)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = train()

        def replay(graph=graph, result=result):
            graph.replay()
            return result

        stats = measure(replay, 15)
        assert torch.nn.functional.cosine_similarity(grad, gradient(model), dim=0).item() > .999
        row = dict(**base, optimized=fast, loss=loss, cosine=cosine, relative_error=error,
                   eager=eager, graph_ms=stats["samples_ms"], eager_tps=4096000/eager["ms"],
                   graph_tps=4096000/stats["ms"])
        print(name, fast, round(row["eager_tps"]), round(row["graph_tps"]), round(cosine, 6),
              round(error, 5), flush=True)
        rows.append(row)
        model.zero_grad(set_to_none=True)
        del replay, graph, result
    return rows


if __name__ == "__main__":
    output = Path("outputs/attention_ab_4060ti.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, rows=[])
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in ("gqa-2", "gdn+qsa", "kda+dsa", "gdp", "kda+gated-mla", "gqa-2",
                     "gdp+sparse-mqa", "dsa", "gated-dsa+indexcache", "csa2", "gqa-2"):
            gc.collect()
            torch.cuda.empty_cache()
            report["rows"].extend(run(name))
            output.write_text(json.dumps(report, indent=2))
