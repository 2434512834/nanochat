"""Launch Base with an admitted GPU preflight's explicit Batch and backend.

Example (from WSL)::

    python -m scripts.base_preflight_launch --report preflight.json \
        --candidate-index 0 -- --dataset-path /data/train

The report authorizes only the model update shape it measured. Base still
requires its normal dataset, schedule, evaluation and checkpoint arguments.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from nanochat.common import saved_fp32_matmul_mode
from nanochat.flash_attention import ATTENTION_BACKENDS
from nanochat.training_config import FP8_RECIPE
from scripts.optimization_experiments import base_cli_preflight_args


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_UNPROBED_OPTIONS = {"--device-type", "--resume-from-step", "--train-profile-dir", "--resume", "--run-id"}
_PREFLIGHT_OPTIONS = {
    "--depth", "--aspect-ratio", "--head-dim", "--max-seq-len", "--attention",
    "--window-pattern", "--long-window", "--short-window", "--ffn-expansion",
    "--ffn-activation", "--ffn-hidden-dim", "--ffn-align", "--embedding-precision", "--device-batch-size",
    "--total-batch-size", "--attention-backend", "--model-seed",
    "--data-shuffle-seed", "--embedding-lr", "--unembedding-lr", "--scalar-lr",
    "--matrix-lr", "--weight-decay", "--independent-documents",
    "--no-independent-documents", "--reset-document-positions",
    "--no-reset-document-positions", "--fa2-deterministic", "--no-fa2-deterministic",
    "--fp8", "--fp8-recipe",
    "--compute-dtype", "--strict-fp32", "--fp32-matmul-mode",
    "--max-grad-norm",
}
_BLOCKED_OPTIONS = _PREFLIGHT_OPTIONS | _UNPROBED_OPTIONS


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_nonnegative(value, label: str) -> float:
    number = float(value)
    _require(math.isfinite(number) and number >= 0, f"invalid {label}")
    return number


def _validate_extra_args(extra_args: list[str]) -> None:
    """Reject Base options that could undo the probed training configuration."""
    for token in extra_args:
        if not token.startswith("--"):
            continue
        option = token.split("=", 1)[0]
        if any(blocked.startswith(option) for blocked in _BLOCKED_OPTIONS):
            raise ValueError(f"Base option {option} would override or bypass GPU preflight")


def _expected_base_args(report: dict, trial: dict, world_size: int, *, legacy=False) -> list[str]:
    requested = report["requested"]
    config = report["model_config"]
    spec = trial["configuration"]
    optimizer = spec["optimizer"]
    options = SimpleNamespace(
        attention=requested["attention"], window_pattern=config["window_pattern"],
        ffn_ratio=Fraction(requested["ffn_ratio"]), ffn_align=requested["ffn_align"],
        embedding_precision=config["embedding_precision"],
        nproc_per_node=world_size, model_seed=spec["model_seed"],
        data_shuffle_seed=report["planned_seeds"]["data_shuffle_seed"],
        long_window=config["long_window"], short_window=config["short_window"],
        fp8=spec["fp8"], **optimizer,
    )
    return base_cli_preflight_args(
        options, depth=requested["depth"],
        aspect_ratio=requested["aspect_ratio"], head_dim=requested["head_dim"],
        trial=trial, sequence_len=config["sequence_len"], legacy=legacy,
    )


def _matching_precision(actual: dict, expected: dict) -> bool:
    return (all(actual.get(key) == expected.get(key) for key in ("compute_dtype", "strict_fp32", "tf32_enabled"))
            and saved_fp32_matmul_mode(actual) == saved_fp32_matmul_mode(expected))


def validated_recommendation(reports: list[dict], candidate_index: int,
                             *, compute_dtype: str, devices: list[dict],
                             precision_policy: dict | None = None) -> tuple[dict, int]:
    """Verify a recommendation, its measured trial, and the visible target GPUs."""
    _require(isinstance(reports, list) and 0 <= candidate_index < len(reports),
             "candidate index does not identify a report entry")
    report = reports[candidate_index]
    gpu = report["gpu_preflight"]
    recommendation = gpu["recommendation"]
    _require(isinstance(recommendation, dict), "candidate has no executable GPU recommendation")
    world_size = gpu["world_size"]
    _require(isinstance(world_size, int) and world_size > 0 and len(devices) >= world_size,
             "visible GPU count does not match preflight world size")
    trials = gpu["trials"]
    trial_index = recommendation["trial_index"]
    _require(isinstance(trial_index, int) and 0 <= trial_index < len(trials),
             "recommendation trial_index is invalid")
    trial = trials[trial_index]
    spec = trial["configuration"]
    config = report["model_config"]
    _require(trial["status"] == "ok" and trial["memory_margin"]["admitted"] is True,
             "recommended trial did not pass memory preflight")
    _require(trial["requested_backend"] == spec["attention_backend"],
             "requested Attention backend differs from the admitted trial")
    _require(spec["compile_model"] is True, "Base always compiles; uncompiled probe is diagnostic only")
    _require(config == spec["model_config"] == recommendation["expected_model_config"],
             "model configuration differs from the admitted trial")
    _require(compute_dtype == report["compute_dtype"] == f"torch.{config['compute_dtype']}",
             "current compute precision differs from preflight")
    reported_precision = report.get("precision_policy")
    if reported_precision is not None:
        if precision_policy is not None:
            _require(_matching_precision(precision_policy, reported_precision),
                     "current precision policy differs from preflight")
        _require(spec.get("precision_policy") == reported_precision,
                 "worker precision policy differs from the candidate report")
    _require(recommendation["device_batch_size"] == trial["batch_size"] == spec["batch_size"],
             "recommended Batch size differs from the admitted trial")
    _require(recommendation["grad_accum_steps"] == spec["grad_accum_steps"],
             "gradient accumulation differs from the admitted trial")
    expected_total = (trial["batch_size"] * config["sequence_len"] * world_size
                      * spec["grad_accum_steps"])
    _require(recommendation["total_batch_size"] == expected_total,
             "total Batch size differs from the admitted trial")
    backend = recommendation["attention_backend"]
    _require(backend in ATTENTION_BACKENDS and backend != "auto"
             and backend == trial["selected_backend"],
             "recommendation must pin the backend actually resolved by the trial")
    _require(spec["attention_backend"] == "auto" or backend == spec["attention_backend"],
             "explicitly requested Attention backend differs from the resolved backend")
    _require(spec["independent_documents"] is False and spec["reset_document_positions"] is False,
             "Segmented preflight reports cannot launch continuous BASE training")
    expected_effective = backend
    _require(recommendation["effective_training_backend"] == expected_effective
             == trial["effective_training_backend"],
             "effective Attention path differs from the admitted trial")
    _require(gpu["recommended_device_batch_size"] == trial["batch_size"]
             and gpu["recommended_attention_backend"] == backend
             and gpu["recommended_effective_training_backend"] == expected_effective
             and gpu["recommended_base_cli_args"] == recommendation["base_cli_args"],
             "top-level GPU recommendation differs from the selected trial")
    _require(spec["model_seed"] == report["planned_seeds"]["model_seed"],
             "model seed differs from the preflight report")
    _require(spec["fp8_recipe"] == FP8_RECIPE, "FP8 recipe is invalid")
    clip_threshold = spec.get("max_grad_norm")
    _require(clip_threshold is None or (
        not isinstance(clip_threshold, bool) and math.isfinite(float(clip_threshold))
        and float(clip_threshold) > 0
    ), "gradient clipping policy is invalid")
    expected_args = _expected_base_args(report, trial, world_size)
    legacy_args = _expected_base_args(report, trial, world_size, legacy=True)
    recorded_args = recommendation["base_cli_args"]
    # Continuous reports from before boundary protection was restored omit the negative flag.
    _require(recorded_args in (expected_args, legacy_args,
                               [arg for arg in legacy_args if arg != "--no-independent-documents"]),
             "Base argv differs from the admitted trial configuration")

    attempts = trial["attempts"]
    _require(1 <= len(attempts) <= 2 and attempts[-1]["status"] == "ok"
             and attempts[-1]["exit_code"] == 0 and not attempts[-1]["timed_out"],
             "selected worker process did not finish successfully")
    _require(len(attempts) == 1 or (spec["attention_backend"] == "auto" and backend == "sdpa"),
             "backend fallback did not follow the isolated auto policy")
    attempted_backend = "sdpa" if len(attempts) == 2 else spec["attention_backend"]
    ranks = attempts[-1]["rank_reports"]
    _require(len(ranks) == world_size, "rank report count differs from world size")
    required_reserve = _finite_nonnegative(trial["memory_margin"]["required_reserve_mib"],
                                        "required memory reserve")
    for rank_index, (rank, device) in enumerate(zip(ranks, devices)):
        _require(rank["status"] == "ok" and rank["rank"] == rank_index
                 and rank["local_rank"] == rank_index
                 and rank["world_size"] == world_size,
                 f"rank {rank_index} did not report a successful matching update")
        _require(rank["resolved_backend"] == backend
                 and rank["effective_training_backend"] == expected_effective
                 and rank["requested_backend"] == attempted_backend
                 and rank["compute_dtype"] == compute_dtype
                 and rank["fp8"] is spec["fp8"]
                 and (not spec["fp8"] or rank["fp8_linear_count"] > 0),
                 f"rank {rank_index} precision, FP8, or Attention path differs")
        if reported_precision is not None:
            _require(_matching_precision(rank.get("precision_policy", {}), reported_precision),
                     f"rank {rank_index} precision policy differs")
        _require(rank["finite_loss_grad_and_parameters"] is True
                 and rank["successful_updates"] == spec["warmup_updates"] + spec["steady_updates"]
                 and rank["batch_size"] == spec["batch_size"]
                 and rank["grad_accum_steps"] == spec["grad_accum_steps"]
                 and rank.get("max_grad_norm") == clip_threshold
                 and isinstance(rank.get("last_gradient_step"), dict),
                 f"rank {rank_index} did not verify finite successful updates")
        gradient_step = rank["last_gradient_step"]
        global_norm = _finite_nonnegative(gradient_step["global_grad_norm"], "global gradient norm")
        coefficient = _finite_nonnegative(gradient_step["clip_coefficient"], "clip coefficient")
        expected_coefficient = (min(1.0, clip_threshold / global_norm)
                                if clip_threshold is not None and global_norm > 0 else 1.0)
        _require(0 < coefficient <= 1 and math.isclose(coefficient, expected_coefficient,
                                                        rel_tol=1e-6, abs_tol=1e-8)
                 and gradient_step["clipped"] is (coefficient < 1.0),
                 f"rank {rank_index} gradient clipping stats differ from the selected policy")
        _require(rank["gpu_name"] == device["name"]
                 and rank["compute_capability"] == device["capability"]
                 and abs(rank["total_memory_mib"] - device["total_memory_mib"]) <= 1,
                 f"GPU {rank_index} topology differs from preflight")
        _require(_finite_nonnegative(device["free_mib"], "current free GPU memory")
                 >= _finite_nonnegative(rank["peak_reserved_mib"], "probed peak GPU memory")
                 + required_reserve,
                 f"GPU {rank_index} no longer has preflight peak plus reserved memory")
    return dict(recommendation, base_cli_args=expected_args), world_size


def build_base_command(reports: list[dict], candidate_index: int,
                       extra_args: list[str], *, compute_dtype: str,
                       devices: list[dict], python: str = sys.executable,
                       precision_policy: dict | None = None) -> list[str]:
    _validate_extra_args(extra_args)
    recommendation, world_size = validated_recommendation(
        reports, candidate_index, compute_dtype=compute_dtype, devices=devices,
        precision_policy=precision_policy,
    )
    from scripts.training_cli import base_parser

    # Compare the parsed configuration, including defaults and option aliases.
    operational = {
        "dataset_path", "model_tag", "run", "num_iterations", "target_train_tokens", "target_flops",
        "eval_every", "eval_tokens", "eval_final_only", "core_metric_every", "core_metric_max_per_task",
        "sample_every", "save_every", "save_every_seconds", "timing_warmup_steps",
    }
    admitted = [*recommendation["base_cli_args"], "--cuda-graph=off", "--compile-projection=off",
                "--compile-rmsnorm=off", "--fused-ce=off"]
    parser = base_parser()
    expected = vars(parser.parse_args(admitted))
    actual = vars(parser.parse_args([*admitted, *extra_args]))
    changed = sorted(key for key in actual if key not in operational and actual[key] != expected[key])
    _require(not changed, f"Base options would override or bypass GPU preflight: {', '.join(changed)}")
    prefix = ([python, "-m", "scripts.base_train"] if world_size == 1 else
              [python, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={world_size}", "--max_restarts=0",
               "-m", "scripts.base_train"])
    return [*prefix, *admitted, *extra_args]


def current_cuda_devices() -> list[dict]:
    import torch

    result = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        free_bytes, _ = torch.cuda.mem_get_info(index)
        result.append({
            "name": properties.name,
            "capability": [properties.major, properties.minor],
            "total_memory_mib": properties.total_memory / 2**20,
            "free_mib": free_bytes / 2**20,
        })
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--candidate-index", type=int, required=True)
    parser.add_argument("--print-command", action="store_true",
                        help="validate and show the command without starting Base")
    parser.add_argument("base_args", nargs=argparse.REMAINDER,
                        help="Base-only options after --, such as --dataset-path")
    args = parser.parse_args(argv)
    extra_args = args.base_args[1:] if args.base_args[:1] == ["--"] else args.base_args
    try:
        import torch
        from nanochat.common import resolve_precision_policy

        reports = json.loads(args.report.read_text(encoding="utf-8"))
        saved_precision = reports[args.candidate_index].get("precision_policy") or {}
        precision = resolve_precision_policy(
            torch.device("cuda:0"), saved_precision.get("compute_dtype"),
            strict_fp32=bool(saved_precision.get("strict_fp32", False)),
            fp32_matmul_mode=saved_fp32_matmul_mode(saved_precision),
        )
        command = build_base_command(
            reports, args.candidate_index, extra_args,
            compute_dtype=str(precision.dtype), devices=current_cuda_devices(),
            precision_policy=precision.as_dict(),
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.error(f"invalid or stale GPU preflight report: {error}")
    print("Validated Base preflight command:", shlex.join(command), flush=True)
    if args.print_command:
        return 0
    import os

    recommendation, _ = validated_recommendation(
        reports, args.candidate_index, compute_dtype=str(precision.dtype),
        devices=current_cuda_devices(), precision_policy=precision.as_dict(),
    )
    from nanochat.model_config import GPTConfig, bind_model_config

    model_binding = bind_model_config(GPTConfig(**recommendation["expected_model_config"]))
    contract = {"version": 1, "model_config": model_binding["model_config"],
                "backend": recommendation["attention_backend"],
                "world_size": reports[args.candidate_index]["gpu_preflight"]["world_size"]}
    return subprocess.call(command, cwd=PROJECT_ROOT,
                           env=dict(os.environ, NANOCHAT_GPU_PREFLIGHT_CONTRACT=json.dumps(contract)))


if __name__ == "__main__":
    raise SystemExit(main())
