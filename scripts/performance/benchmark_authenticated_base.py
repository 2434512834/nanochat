"""Plan or repeat short, single-GPU BASE runs using an existing P0 audit."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from scripts.base.rtx3090_benchmark import SOURCE_FILES, TARGET_GPUS, Utilization, hardware
from scripts.diagnostics.profile_report import read_profile, step_records, summarize_records
from scripts.tokenizer.reuse_tokenizer import reuse_tokenizer
from tasks.eval_artifacts import atomic_write_json, file_sha256

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    "3090": {"depth": 12, "sequence_length": 1024, "microbatch": 2, "tokens_per_update": 16384},
    "4090": {"depth": 12, "sequence_length": 1024, "microbatch": 2, "tokens_per_update": 16384},
    "a800": {"depth": 18, "sequence_length": 2048, "microbatch": 4, "tokens_per_update": 65536},
}
COMPILE_MODES = ("eager", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-gpu", choices=TARGET_GPUS, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--data-audit-report", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new independent run directory")
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=3090)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--wall-budget-seconds", type=int, default=10800)
    parser.add_argument("--compile-mode", choices=COMPILE_MODES, default="eager")
    parser.add_argument("--compile-optimizer", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--attention-backend", choices=("sdpa", "fa2"), required=True)
    parser.add_argument(
        "--loss-impl", choices=("full", "chunked", "chunked_global", "liger_fused"), default="full",
    )
    parser.add_argument("--loss-chunk-size", type=int, help="set the chunk size for an isolated loss trial")
    parser.add_argument("--optimizer-impl", choices=("muon", "adamw"), default="muon")
    parser.add_argument("--adamw-lr", type=float, default=3e-4, help="learning rate for the AdamW comparison group")
    parser.add_argument("--qkv-fusion", action="store_true")
    parser.add_argument("--microbatch", type=int, help="override only the microbatch, keeping update tokens fixed")
    parser.add_argument("--prefetch-depth", type=int, default=2, help="0 disables async loading")
    parser.add_argument("--copy-stream", action="store_true")
    parser.add_argument("--training-timing-sync", choices=("device", "consumer"), default="device")
    parser.add_argument("--trace", action="store_true", help="write a separate operator timeline during each run")
    parser.add_argument("--execute", action="store_true", help="launch the bounded trials instead of printing a plan")
    return parser


def git_value(*args):
    completed = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return completed.stdout.strip() if completed.returncode == 0 else None


def make_plan(args):
    if args.optimizer_impl == "adamw" and (not math.isfinite(args.adamw_lr) or args.adamw_lr <= 0):
        raise ValueError("--adamw-lr must be positive and finite")
    if args.qkv_fusion and args.optimizer_impl != "adamw":
        raise ValueError("--qkv-fusion requires --optimizer-impl=adamw")
    if args.loss_chunk_size is not None and (
        args.loss_impl not in {"chunked", "chunked_global"} or args.loss_chunk_size < 1
    ):
        raise ValueError("--loss-chunk-size requires chunked loss and a positive size")
    if args.training_timing_sync == "consumer" and not args.copy_stream:
        raise ValueError("--training-timing-sync=consumer requires --copy-stream")
    if args.prefetch_depth < 0 or (args.copy_stream and not args.prefetch_depth):
        raise ValueError("--prefetch-depth must be non-negative and positive with --copy-stream")
    shape = PROFILES[args.target_gpu].copy()
    if args.microbatch is not None:
        shape["microbatch"] = args.microbatch
    if shape["microbatch"] < 1 or shape["tokens_per_update"] % (
        shape["microbatch"] * shape["sequence_length"]
    ):
        raise ValueError("--microbatch must divide the original sequences per optimizer update")
    for name in ("data_dir", "data_audit_report", "tokenizer_dir", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().absolute())
    compile_args = (
        ["--no-compile"] if args.compile_mode == "eager"
        else ["--compile", "--compile-mode", args.compile_mode]
    )
    common = [
        "--device-type", "cuda", "--hardware-preset", "off", "--seed", str(args.seed),
        "--optimizer-impl", args.optimizer_impl, "--no-tie-embedding", "--loss-impl", args.loss_impl,
        "--depth", str(shape["depth"]), "--head-dim", "64", "--gqa-group-size", "3",
        "--max-seq-len", str(shape["sequence_length"]),
        "--device-batch-size", str(shape["microbatch"]),
        "--total-batch-size", str(shape["tokens_per_update"]),
        "--eval-tokens", str(shape["tokens_per_update"]),
        "--data-dir", str(args.data_dir), "--data-audit-report", str(args.data_audit_report),
        "--num-iterations", str(args.steps), "--eval-every", str(args.steps), "--no-eval-at-start",
        "--save-every", str(args.steps), "--no-save-best-checkpoint",
        "--core-metric-every", "-1", "--sample-every", "-1", "--no-final-sample",
        "--profile-every", "1", "--run", "dummy",
        *compile_args,
    ]
    if args.qkv_fusion:
        common.append("--qkv-fusion")
    if args.optimizer_impl == "adamw":
        common.extend(["--adamw-lr", str(args.adamw_lr)])
    if args.loss_chunk_size is not None:
        common.extend(["--loss-chunk-size", str(args.loss_chunk_size)])
    if args.prefetch_depth:
        common.extend(["--async-dataloader", "--dataloader-prefetch", str(args.prefetch_depth)])
    else:
        common.append("--no-async-dataloader")
    if args.copy_stream:
        common.append("--dataloader-cuda-stream")
    common.extend(["--training-timing-sync", args.training_timing_sync])
    if args.compile_optimizer is not None:
        common.append("--compile-optimizer" if args.compile_optimizer else "--no-compile-optimizer")
    common.extend(["--attention-backend", args.attention_backend])
    runs = []
    for index in range(1, args.repeats + 1):
        directory = args.output_dir / f"trial-{index:02d}"
        profile = directory / "train.jsonl"
        trace_args = (
            ["--trace-dir", str(directory / "traces"), "--trace-start-step", str(args.warmup),
             "--trace-warmup-steps", "0", "--trace-active-steps", str(min(3, args.steps - args.warmup))]
            if args.trace else []
        )
        runs.append({
            "directory": str(directory),
            "profile": str(profile),
            "argv": [sys.executable, "-m", "scripts.base.base_train", "--model-tag", "baseline",
                     "--profile-jsonl", str(profile), *common, *trace_args],
            "environment": {"NANOCHAT_BASE_DIR": str(directory), "NANOCHAT_DTYPE": args.precision,
                            "NANOCHAT_TOKENIZER_TYPE": "bpe"},
        })
    return {
        "schema": "nanochat.authenticated_base_benchmark.v1",
        "target_gpu": args.target_gpu, "source_revision": git_value("rev-parse", "HEAD"),
        "source_branch": git_value("branch", "--show-current"),
        "working_tree_has_tracked_edits": bool(git_value("status", "--porcelain", "--untracked-files=no")),
        "runner_sha256": file_sha256(Path(__file__)),
        "source_files_sha256": {file: file_sha256(ROOT / file) for file in SOURCE_FILES},
        "shape": shape, "seed": args.seed, "precision": args.precision,
        "steps": args.steps, "warmup": args.warmup, "repeats": args.repeats,
        "compile_mode": args.compile_mode, "compile_optimizer": args.compile_optimizer,
        "optimizer_impl": args.optimizer_impl, "qkv_fusion": args.qkv_fusion,
        "loss_impl": args.loss_impl, "loss_chunk_size": args.loss_chunk_size,
        "attention_backend_requested": args.attention_backend, "trace": args.trace,
        "training_timing_sync": args.training_timing_sync,
        "wall_budget_seconds": args.wall_budget_seconds, "tokenizer_dir": str(args.tokenizer_dir),
        "expected_vocab_size": 13000, "runs": runs, "status": "planned",
    }


def measured_trial(path, *, steps, warmup, expected_tokens):
    records = read_profile(path)
    starts = [record for record in records if record.get("event") == "run_start"]
    if len(starts) != 1 or records[-1].get("event") != "run_end":
        raise ValueError("expected one complete BASE profile")
    start = starts[0]
    updates = step_records(records)
    if [record.get("step") for record in updates] != list(range(1, steps + 1)):
        raise ValueError("trial did not apply exactly the planned optimizer updates")
    if any(record.get("batch_tokens") != expected_tokens for record in updates):
        raise ValueError("train profile disagrees with the batch token budget")
    intervals = [float(record["dt_sec"]) for record in updates]
    if not all(math.isfinite(value) and value > 0 for value in intervals):
        raise ValueError("profile contains an invalid update time")
    steady = intervals[warmup:]
    index = math.ceil(0.95 * len(steady)) - 1
    end = records[-1]
    if end.get("total_training_tokens_seen") != steps * expected_tokens:
        raise ValueError("final BASE token counter disagrees with the plan")
    if not isinstance(end.get("parameter_count"), int) or end["parameter_count"] < 1:
        raise ValueError("BASE profile is missing its final model parameter count")
    report = summarize_records(records, source=path, min_step=warmup + 1)
    steady_wall = None
    wall_start = updates[warmup - 1].get("update_finished_monotonic") if warmup else None
    wall_end = updates[-1].get("update_finished_monotonic")
    if wall_start is not None and wall_end is not None:
        steady_wall = wall_end - wall_start
        if not math.isfinite(steady_wall) or steady_wall <= 0:
            raise ValueError("profile contains an invalid steady-state wall-clock interval")
    return {
        **report,
        "model_config": start["model_config"],
        "parameter_count": end["parameter_count"],
        "data_fingerprint": start["data_fingerprint"],
        "tokenizer_fingerprint": start["tokenizer_fingerprint"],
        "training_contract": start["training_contract"]["fingerprint"],
        "attention_backend": start["user_config"]["effective_attention_backend"],
        "training_timing_sync": start.get("training_timing_sync"),
        "compile_optimizer_resolved": start["user_config"].get("compile_optimizer_resolved"),
        "first_update_seconds": intervals[0],
        "warmup_update_seconds": sum(intervals[:warmup]),
        "steady_update_median_seconds": statistics.median(steady),
        "steady_update_mean_seconds": statistics.mean(steady),
        "steady_update_p95_seconds": sorted(steady)[index],
        "steady_tokens_per_second": len(steady) * expected_tokens / sum(steady),
        "steady_wall_seconds": steady_wall,
        "steady_wall_tokens_per_second": len(steady) * expected_tokens / steady_wall if steady_wall else None,
        "nominal_tokens": steps * expected_tokens,
    }


def run_trials(args, plan):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / "benchmark.json"
    deadline = time.perf_counter() + args.wall_budget_seconds
    plan["hardware"] = device_info = hardware(args.target_gpu)
    if device_info.get("blocker") or (
        args.precision == "bfloat16" and not device_info["supported_precisions"]["bf16"]["supported"]
    ):
        plan["status"] = "blocked"
        plan["reason"] = device_info.get("blocker") or device_info["supported_precisions"]["bf16"]["reason"]
        atomic_write_json(path, plan, pretty=True)
        return 2
    if not shutil.which("timeout"):
        plan.update(status="blocked", reason="GNU timeout is required to bound the training subprocess")
        atomic_write_json(path, plan, pretty=True)
        return 2
    plan["status"] = "running"
    plan["trials"] = []
    atomic_write_json(path, plan, pretty=True)

    uuid = str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))
    for run in plan["runs"]:
        result = {"directory": run["directory"], "status": "pending"}
        plan["trials"].append(result)
        try:
            directory = Path(run["directory"])
            directory.mkdir()
            fingerprint = reuse_tokenizer(args.tokenizer_dir, directory / "tokenizer", expected_vocab_size=13000)
            remaining = math.floor(deadline - time.perf_counter()) - 5
            if remaining <= 0:
                result.update(status="blocked", reason="wall-clock budget exhausted before launch")
                break
            with (directory / "train.log").open("x", encoding="utf-8") as log, Utilization(uuid) as telemetry:
                started = time.perf_counter()
                completed = subprocess.run(
                    ["timeout", "--kill-after=5s", f"{remaining}s", *run["argv"]],
                    cwd=ROOT, env={**os.environ, **run["environment"]}, stdout=log,
                    stderr=subprocess.STDOUT, check=False,
                )
                elapsed = time.perf_counter() - started
            result.update(wall_seconds=elapsed, returncode=completed.returncode,
                          gpu_utilization_percent=telemetry.values, gpu_power_watts=telemetry.power_watts,
                          gpu_used_mib=telemetry.memory_used_mib)
            if completed.returncode:
                result.update(status="timeout" if completed.returncode in {124, 137} else "failed")
                break
            report = measured_trial(
                run["profile"], steps=args.steps, warmup=args.warmup,
                expected_tokens=plan["shape"]["tokens_per_update"],
            )
            if report["tokenizer_fingerprint"] != fingerprint:
                raise ValueError("BASE profile tokenizer differs from the copied bundle")
            result.update(status="measured", **report,
                          end_to_end_tokens_per_second=report["nominal_tokens"] / elapsed)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            result.update(status="failed", reason=str(exc))
            break
        finally:
            atomic_write_json(path, plan, overwrite=True, pretty=True)

    results = plan["trials"]
    complete = len(results) == args.repeats and all(row["status"] == "measured" for row in results)
    if complete:
        keys = ("training_contract", "data_fingerprint", "tokenizer_fingerprint", "parameter_count")
        complete = all(all(row[key] == results[0][key] for key in keys) for row in results[1:])
        if not complete:
            plan["reason"] = "training configuration or corpus identity changed across repetitions"
    if complete:
        metrics = ["steady_tokens_per_second", "end_to_end_tokens_per_second", "wall_seconds"]
        if all(row["steady_wall_tokens_per_second"] is not None for row in results):
            metrics.extend(["steady_wall_tokens_per_second", "steady_wall_seconds"])
        plan["summary"] = {
            key: {"median": statistics.median(values), "min": min(values), "max": max(values)}
            for key in metrics
            for values in ([row[key] for row in results],)
        }
    plan["status"] = "completed" if complete else "incomplete"
    atomic_write_json(path, plan, overwrite=True, pretty=True)
    return int(not complete)


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if not (0 <= args.warmup < args.steps and args.repeats > 0 and args.seed >= 0 and args.prefetch_depth >= 0
            and 0 < args.wall_budget_seconds <= 10800):
        parser.error("invalid warmup, repeat, prefetch, seed or wall budget; maximum wall budget is 10800 seconds")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("use a single visible GPU and run outside torchrun")
    try:
        plan = make_plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    return run_trials(args, plan)


if __name__ == "__main__":
    sys.exit(main())
