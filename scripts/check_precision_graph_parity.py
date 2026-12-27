"""Compare matched eager and captured BF16 updates, including optimizer state."""

import argparse
import json
from pathlib import Path

import torch

from nanochat.run_identity import _write_json_atomic
from scripts.bench_precision_training import build, update


def snapshot(model, optimizer):
    named = dict(model.named_parameters())
    return {name: (parameter, parameter.grad, optimizer.state[parameter]) for name, parameter in named.items()}


def compare(eager, graphed, eopt, gopt, el, gl, step):
    left, right = snapshot(eager, eopt), snapshot(graphed, gopt)
    if left.keys() != right.keys():
        raise ValueError("Graph and eager parameter names differ")
    maxima = {key: 0. for key in ("loss", "param", "grad", "exp_avg", "exp_avg_sq")}

    def check(key, a, b):
        if a.shape != b.shape or a.dtype != b.dtype or not (a.isfinite().all() and b.isfinite().all()):
            raise ValueError(f"Invalid or mismatched {key} tensors at update {step}")
        torch.testing.assert_close(a, b, msg=lambda text: f"{key} at update {step}: {text}")
        maxima[key] = max(maxima[key], (a.float() - b.float()).abs().max().item())

    check("loss", el, gl)
    for name, (parameter, grad, state) in left.items():
        peer, peer_grad, peer_state = right[name]
        if (grad is None) != (peer_grad is None):
            raise ValueError(f"Gradient presence differs for {name}")
        check("param", parameter, peer)
        if grad is None:
            if state or peer_state:
                raise ValueError(f"Unexpected optimizer state for {name}")
            continue
        check("grad", grad, peer_grad)
        if state["step"].item() != step or peer_state["step"].item() != step:
            raise ValueError(f"Optimizer updates differ for {name} at step {step}")
        for key in ("exp_avg", "exp_avg_sq"):
            check(key, state[key], peer_state[key])
    return {"step": step, "loss_eager": el.item(), "loss_graph": gl.item(),
            **{f"max_{key}_abs": value for key, value in maxima.items()}}


def run(attention_policy="best", *, fa2_deterministic=True):
    torch.manual_seed(42026)
    tokens = torch.randint(8192, (2, 2049), device="cuda")
    eager, eopt, _, _ = build("bf16", attention_policy)
    graphed, gopt, _, _ = build("bf16", attention_policy)
    if fa2_deterministic and eager.attention_backend == "fa2":
        for model in (eager, graphed):
            for block in model.transformer.h:
                block.attn.fa2_deterministic = True
    for _ in range(10):
        update(eager, eopt, None, tokens, graph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            update(graphed, gopt, None, tokens, graph=True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        gl = update(graphed, gopt, None, tokens, graph=True)
    rows = []
    for step in range(11, 52):
        el = update(eager, eopt, None, tokens, graph=True)
        graph.replay()
        if step in (11, 12, 16, 21, 31, 41, 51):
            rows.append(compare(eager, graphed, eopt, gopt, el, gl, step))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--attention-policy", choices=("best", "sdpa"), default="best")
    parser.add_argument("--fa2-deterministic", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    report = {"attention_policy": args.attention_policy, "fa2_deterministic": args.fa2_deterministic}
    try:
        report.update(status="PASS", rows=run(args.attention_policy, fa2_deterministic=args.fa2_deterministic))
    except (AssertionError, ValueError, RuntimeError) as error:
        report.update(status="FAIL", rows=[], reason=str(error))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(args.output, report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
