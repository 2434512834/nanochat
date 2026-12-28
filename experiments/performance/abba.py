"""Isolated full-update ABBA experiment for attention execution paths.

Run from the repository root: python -m experiments.performance.abba
"""
import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer

from scripts.bench_attention import build_case
from nanochat.attention_report import hybrid_execution


def one(label, warmup, steps):
    gc.collect()
    torch.cuda.empty_cache()
    model, tokens, _, meta = build_case("gdn+qsa", 2048)
    for layer in model.transformer.h:
        layer.attn.full_sequence_backend = "fla" if label == "optimized" else None
        layer.attn.local_4060_kernels = label == "optimized"
    optimizer = mixed_optimizer(model, lr=3e-4)

    def step(events=None):
        optimizer.zero_grad(set_to_none=True)
        if events: events[0].record()
        loss = model(tokens[:, :2048], targets=tokens[:, 1:2049])
        if events: events[1].record()
        loss.backward()
        if events: events[2].record()
        optimizer.step()
        if events: events[3].record()
        return loss.detach()

    # Step one is used only for matched numerical comparison.
    first_loss = float(step())
    execution = hybrid_execution(model)
    gradient = torch.cat([p.grad.detach().float().flatten() for p in model.parameters()
                          if p.grad is not None]).cpu()
    parameters = torch.cat([p.detach().float().flatten() for p in model.parameters()]).cpu()
    for _ in range(warmup - 1):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    event_rows = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(steps)]
    wall_start = time.perf_counter()
    losses = [step(events) for events in event_rows]
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1000 / steps
    stages = [[events[i].elapsed_time(events[i + 1]) for i in range(3)] for events in event_rows]
    total_gpu = [sum(row) for row in stages]
    row = dict(label=label, params=meta["params"], first_loss=first_loss, execution=execution,
               last_loss=float(losses[-1]), wall_step_ms=wall_ms, tokens_s=4096000 / wall_ms,
               gpu_p50_ms=statistics.median(total_gpu), gpu_p95_ms=sorted(total_gpu)[math.ceil(.95*steps)-1],
               stage_ms=dict(forward=statistics.median(x[0] for x in stages),
                             backward=statistics.median(x[1] for x in stages),
                             optimizer=statistics.median(x[2] for x in stages)),
               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
               loss_finite=all(torch.isfinite(x).item() for x in losses),
               gradients_finite=all(p.grad is None or torch.isfinite(p.grad).all().item()
                                    for p in model.parameters()),
               parameters_finite=all(torch.isfinite(p).all().item() for p in model.parameters()),
               samples_gpu_ms=total_gpu)
    return row, gradient, parameters


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--summarize-existing", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("outputs/performance_audit/gdn_qsa_abba.json"))
    parser.add_argument("--summary", type=Path)
    args=parser.parse_args()
    if args.rounds<3 or args.warmup<5 or args.steps<20:
        parser.error("Requires at least 3 ABBA rounds, 5 warmup steps, and 20 measured steps")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    from experiments.performance.report import FailedMeasurement, capture_environment, read_evidence, validate_abba
    from nanochat.run_identity import _write_json_atomic
    from scripts.bench_attention_training_audit import safe_result

    destination = args.summary or args.out.with_name(args.out.stem + ".summary.json")
    if destination.resolve() == args.out.resolve():
        parser.error("Summary must be separate from the raw measurements")
    if args.summarize_existing:
        try:
            report, digest = read_evidence(args.out)
        except (OSError, ValueError) as error:
            destination.parent.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(destination, {"status": "INCOMPLETE", "reason": str(error), "summary": None})
            return 1
    else:
        if args.out.exists():
            parser.error("Choose a fresh raw measurement output")
        report=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                    measurement_environment=capture_environment(),
                    config=dict(rounds=args.rounds, warmup=args.warmup, steps=args.steps, seed=2026,
                                repeat_unit="same_process_abba_round"), rows=[])
        reference=None
        for index, label in enumerate("abba"*args.rounds):
            row, gradient, parameters=one("default" if label=="a" else "optimized",args.warmup,args.steps)
            row.update(trial=index, seed=2026)
            if reference is None:
                reference=(row["first_loss"],gradient,parameters)
            row["vs_default"]={
                "loss_abs":abs(row["first_loss"]-reference[0]),
                "gradient_max_abs":(gradient-reference[1]).abs().max().item(),
                "gradient_rel_l2":((gradient-reference[1]).norm()/reference[1].norm()).item(),
                "gradient_cosine":torch.nn.functional.cosine_similarity(
                    gradient.double(),reference[1].double(),dim=0).item(),
                "parameter_after_first_max_abs":(parameters-reference[2]).abs().max().item()}
            row = safe_result(row)
            report["rows"].append(row)
            _write_json_atomic(args.out, report)
            print(row["label"], round(row["tokens_s"]) if row["tokens_s"] is not None else None,
                  row["vs_default"]["gradient_cosine"], flush=True)
            if row.get("status") == "FAIL":
                break
        _, digest = read_evidence(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        validate_abba(report)
    except (KeyError, ValueError, TypeError) as error:
        _write_json_atomic(destination, {"status": "FAIL" if isinstance(error, FailedMeasurement) else "INCOMPLETE",
                                         "reason": str(error), "source_sha256": digest, "summary": None})
        return 1
    if any("trial" not in row or "seed" not in row for row in report["rows"]):
        _write_json_atomic(destination, {"status": "UNVERIFIED", "source_sha256": digest,
                                         "reason": "Legacy rows lack trial and seed identities", "summary": None})
        return 1
    executions = {label: {json.dumps(row.get("execution"), sort_keys=True)
                          for row in report["rows"] if row["label"] == label}
                  for label in ("default", "optimized")}
    if (any(len(paths) != 1 or "null" in paths for paths in executions.values())
            or executions["default"] == executions["optimized"]):
        _write_json_atomic(destination, {"status": "UNVERIFIED", "source_sha256": digest,
                                         "reason": "Distinct repeatable executed paths were not established",
                                         "summary": None})
        return 1
    grouped={key:[r["wall_step_ms"] for r in report["rows"] if r["label"]==key]
             for key in ("default", "optimized")}
    report["summary"]={key:dict(wall_ms_median=statistics.median(values),
                                 wall_ms_cv_pct=statistics.pstdev(values)/statistics.mean(values)*100,
                                 tokens_s=4096000/statistics.median(values)) for key,values in grouped.items()}
    report["summary"]["gain_pct"]=(report["summary"]["optimized"]["tokens_s"]/
                                     report["summary"]["default"]["tokens_s"]-1)*100
    _write_json_atomic(destination, {"status": "MEASURED", "source_sha256": digest, "summary": report["summary"],
                                     "repeat_unit": "same_process_abba_round"})
    return 0


if __name__=="__main__":
    raise SystemExit(main())
