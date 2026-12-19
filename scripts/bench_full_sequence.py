"""Whole-sequence BF16 benchmark with FA2 GQA-2 as the control."""
import argparse
import gc
import json
from pathlib import Path

import torch

from nanochat.attention import RECURRENT
from scripts.bench_attention import build_case, measure


def gradient(model):
    return torch.cat([p.grad.detach().flatten().float() for layer in model.transformer.h
                      for p in layer.attn.parameters() if p.grad is not None])


def compare(name, length, repeats, graphs=False):
    model, _, train, base = build_case(name, length)
    if name in ("gqa-2", "mha", "gqa-4", "mla"):
        model.configure_attention_backend("cuda", "fa2")
        candidates = ["fa2"]
    elif name in RECURRENT or name == "gdn+qsa":
        candidates = ["torch", "fla"]
    else:
        candidates = ["torch"]
    if graphs:
        candidates = candidates[-1:]
    ref = None
    for backend in candidates:
        for block in model.transformer.h:
            block.attn.full_sequence_backend = backend
        loss = train().item()
        grad = gradient(model)
        if ref is None:
            ref = loss, grad
        cosine = torch.nn.functional.cosine_similarity(ref[1], grad, dim=0).item()
        error = ((grad - ref[1]).norm() / ref[1].norm()).item()
        assert abs(loss - ref[0]) < 0.01 and cosine > 0.99, (name, loss, ref[0], cosine, error)
        if graphs:
            for _ in range(3):
                train()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                captured = train()

            def replay():
                graph.replay()
                return captured

            stats = measure(replay, repeats)
            stats["peak_MiB"] = None  # graph pool allocation predates the measurement
            torch.testing.assert_close(captured, captured.new_tensor(loss), atol=0.001, rtol=0.001)
            assert torch.nn.functional.cosine_similarity(grad, gradient(model), dim=0).item() > 0.999
        else:
            stats = measure(train, repeats)
        row = dict(**base, backend=backend, loss=loss, grad_cos=cosine, relative_grad_error=error,
                   **stats, tps=2000 * length / stats["ms"])
        print(name, backend, round(row["tps"]), row["peak_MiB"], cosine, error, flush=True)
        yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", default=["gqa-2", "mha", "gqa-4", "mla", "gdn+qsa",
                        "kda+dsa", "gdp", "kda+gated-mla", "gdp+sparse-mqa", "dsa",
                        "gated-dsa+indexcache", "csa2", "gqa-2"])
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--graphs", action="store_true", help="Compare static CUDA graph replay for the fastest paths")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--out", type=Path, default=Path("full_sequence.json"))
    args = parser.parse_args()
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  repeats=args.repeats, graphs=args.graphs, rows=[])
    for name in args.names:
        gc.collect()
        torch.cuda.empty_cache()
        for row in compare(name, args.length, args.repeats, args.graphs):
            report["rows"].append(row)
            args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
