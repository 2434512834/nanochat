"""Whole-sequence BF16 benchmark with FA2 GQA-2 as the control."""
import argparse
import gc
from importlib.util import find_spec
from pathlib import Path

import torch

from nanochat.attention import RECURRENT
from nanochat.attention_report import profile_attention_call
from scripts.bench_attention import build_case, measure
from scripts.bench_attention_training_audit import publish_report


def gradient(model):
    return {name: None if p.grad is None else p.grad.detach().float().cpu()
            for name, p in model.named_parameters()}


def assert_finite_close(actual, expected, *, name, atol, rtol):
    if not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
        raise ValueError(f"Nonfinite {name}")
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, msg=lambda s: f"{name}: {s}")


def compare_gradients(reference, candidate, *, rtol=0.05, atol=1e-3):
    if not reference or set(reference) != set(candidate):
        raise ValueError("Independent reference must cover the same named parameters")
    worst_relative = worst_absolute = 0.0
    for name, expected in reference.items():
        actual = candidate[name]
        if expected is None or actual is None:
            if expected is not actual:
                raise ValueError(f"Gradient presence differs for {name}")
            continue
        assert_finite_close(actual, expected, name=f"gradient for {name}", rtol=rtol, atol=atol)
        error = actual - expected
        absolute, scale = error.norm().item(), expected.norm().item()
        relative = absolute / scale if scale else (0.0 if not absolute else float("inf"))
        if scale and relative > rtol and absolute > atol:
            raise ValueError(f"Gradient scale or relative error differs for {name}: {relative}")
        if not scale and absolute > atol:
            raise ValueError(f"Expected zero gradient for {name}")
        worst_relative = max(worst_relative, relative if scale else 0.0)
        worst_absolute = max(worst_absolute, error.abs().max().item() if error.numel() else 0.0)
    return {"max_relative_grad_error": worst_relative, "max_absolute_grad_error": worst_absolute}


def evidence(model, logits, loss):
    grads = gradient(model)
    # Compare one identical optimizer update from the same master weights,
    # independently of the timed forward/backward or captured graph.
    weights = {name: torch.nn.Parameter(value.detach().float().cpu())
               for name, value in model.named_parameters() if grads[name] is not None}
    optimizer = torch.optim.AdamW(weights.values(), lr=3e-4, foreach=False)
    for name, weight in weights.items():
        weight.grad = grads[name]
    optimizer.step()
    return logits.detach().float().cpu(), loss.detach().float().cpu(), grads, weights


def compare_evidence(reference, actual):
    if reference is None:
        raise ValueError("Independent reference is missing")
    logits, loss, grads, updated = actual
    assert_finite_close(logits, reference[0], name="logits", atol=0.03, rtol=0.02)
    assert_finite_close(loss, reference[1], name="loss", atol=0.01, rtol=0)
    result = compare_gradients(reference[2], grads)
    if updated.keys() != reference[3].keys():
        raise ValueError("Updated parameter names differ")
    for name, weight in updated.items():
        assert_finite_close(weight, reference[3][name], name=f"updated {name}", atol=6e-4, rtol=1e-5)
    return result


class BackendUnavailable(RuntimeError):
    pass


def compare(name, length, repeats, graphs=False, *, dense_backend="fa2"):
    model, tokens, train, base = build_case(name, length)
    inputs = tokens[:, :length]
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        with torch.no_grad():
            reference_logits = model(inputs)
        reference = evidence(model, reference_logits, train())
    del reference_logits
    if name in ("gqa-2", "mha", "gqa-4", "mla"):
        if dense_backend == "fa2" and find_spec("flash_attn") is None:
            raise BackendUnavailable("FA2 requires the local flash_attn package")
        model.configure_attention_backend("cuda", dense_backend)
        candidates = [dense_backend]
    elif name in RECURRENT or name == "gdn+qsa":
        candidates = ["torch", "fla"]
    else:
        candidates = ["torch"]
    if graphs:
        candidates = candidates[-1:]
    for backend in candidates:
        for block in model.transformer.h:
            block.attn.full_sequence_backend = backend
        with torch.no_grad():
            logits = model(inputs)
            execution = profile_attention_call(model, lambda: model(inputs), requested=backend)
        loss = train()
        actual = evidence(model, logits, loss)
        del logits
        comparison = compare_evidence(reference, actual)
        graph_comparison = None
        if graphs:
            for _ in range(3):
                train()
            forward_graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(forward_graph, stream=torch.cuda.current_stream()):
                graph_logits = model(inputs)
            forward_graph.replay()
            replay_logits = graph_logits.detach().float().cpu()
            del graph_logits, forward_graph
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                captured = train()

            def replay():
                graph.replay()
                return captured

            replay()
            replay_evidence = evidence(model, replay_logits, captured)
            graph_comparison = compare_evidence(actual, replay_evidence)
            del replay_evidence, replay_logits
            stats = measure(replay, repeats)
            stats["peak_MiB"] = None  # graph pool allocation predates the measurement
        else:
            stats = measure(train, repeats)
        row = dict(**base, backend=backend, loss=loss.item(), eager_correctness=comparison,
                   graph_correctness=graph_comparison, reference_backend="torch/sdpa-math",
                   eager_execution=execution, timed_execution="cuda_graph" if graphs else "eager",
                   **stats, tps=2000 * length / stats["ms"])
        print(name, backend, round(row["tps"]), row["peak_MiB"], comparison, flush=True)
        yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", default=["gqa-2", "mha", "gqa-4", "mla", "gdn+qsa",
                        "kda+dsa", "gdp", "kda+gated-mla", "gdp+sparse-mqa", "dsa",
                        "gated-dsa+indexcache", "csa2", "gqa-2"])
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--graphs", action="store_true", help="Compare static CUDA graph replay for the fastest paths")
    parser.add_argument("--dense-backend", choices=("fa2", "sdpa"), default="fa2")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--out", type=Path, default=Path("full_sequence.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output report")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  torch=torch.__version__, cuda=torch.version.cuda,
                  repeats=args.repeats, graphs=args.graphs, rows=[])
    if not torch.cuda.is_available():
        report.update(status="BLOCKED", reason="CUDA unavailable")
        publish_report(args.out, report)
        return
    for name in args.names:
        gc.collect()
        torch.cuda.empty_cache()
        try:
            for row in compare(name, args.length, args.repeats, args.graphs, dense_backend=args.dense_backend):
                report["rows"].append(dict(row, status="PASS"))
                publish_report(args.out, report)
        except BackendUnavailable as error:
            report["rows"].append(dict(name=name, status="BLOCKED", error=str(error)))
            publish_report(args.out, report)
        except (AssertionError, ValueError, RuntimeError) as error:
            report["rows"].append(dict(name=name, status="FAIL", error=str(error)))
            publish_report(args.out, report)


if __name__ == "__main__":
    if torch.cuda.is_available():
        with torch.cuda.stream(torch.cuda.Stream()):
            main()
    else:
        main()
