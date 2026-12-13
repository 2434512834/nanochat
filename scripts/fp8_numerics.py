"""Measure FP8 training matmul numerics for the Linear shapes in a GPT config.

Run in Linux/WSL with the project environment, for example:

    NANOCHAT_DTYPE=bfloat16 .venv/bin/python -m scripts.fp8_numerics \
        --model-config model_config.json --device cuda \
        --device-batch-size 1 --output fp8_numerics.json

Without --thresholds the result is a measurement, never an acceptance pass.
--control-only runs strict FP32 and BF16 and requires no FP8-capable GPU.
The script does not replace a paired, multi-rank training quality comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
from dataclasses import asdict, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import resolve_precision_policy
from nanochat.fp8 import Float8Linear, tensorwise_scale_diagnostics
from nanochat.gpt import GPT, GPTConfig


SCENARIOS = ("normal", "zero", "extreme", "outlier")
QUANTILES = (0.5, 0.99)
OUTPUTS = ("forward", "grad_input", "grad_weight")
FP8_DTYPES = {
    "input": torch.float8_e4m3fn,
    "weight": torch.float8_e4m3fn,
    "grad_output": torch.float8_e5m2,
}


def load_model_config(path: Path) -> GPTConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("model config must be a JSON object")
    values = raw.get("model_config", raw)
    if not isinstance(values, dict):
        raise ValueError("model_config must be a JSON object")
    allowed = {field.name for field in fields(GPTConfig)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown GPTConfig fields: {sorted(unknown)}")
    return GPTConfig(**values)


def eligible_shapes(config: GPTConfig) -> list[dict]:
    """Use exactly the Base FP8 filter, retaining all module names per shape."""
    with torch.device("meta"):
        model = GPT(GPTConfig(**asdict(config)))
    by_shape: dict[tuple[int, int], list[str]] = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if module.in_features % 16 or module.out_features % 16:
            continue
        if min(module.in_features, module.out_features) < 128:
            continue
        by_shape.setdefault((module.in_features, module.out_features), []).append(name)
    return [
        {"in_features": in_features, "out_features": out_features,
         "modules": sorted(names)}
        for (in_features, out_features), names in sorted(by_shape.items())
    ]


def _generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def make_case(
    rows: int, in_features: int, out_features: int, scenario: str,
    *, seed: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")
    generator = _generator(device, seed)
    x = torch.randn((rows, in_features), generator=generator, device=device)
    weight = torch.randn((out_features, in_features), generator=generator,
                         device=device) / math.sqrt(in_features)
    grad_output = torch.randn((rows, out_features), generator=generator,
                              device=device) / math.sqrt(out_features)
    if scenario == "zero":
        x.zero_()
    elif scenario == "extreme":
        # Large and small finite operands with a finite FP32 reference product.
        x.mul_(1e4)
        weight.mul_(1e-4)
        grad_output.mul_(1e2)
    elif scenario == "outlier":
        x[0, 0] = 256
        weight[0, 0] = 16
        grad_output[0, 0] = 64
    return x, weight, grad_output


def run_variant(
    x_base: torch.Tensor, weight_base: torch.Tensor,
    grad_base: torch.Tensor, variant: str,
) -> dict[str, torch.Tensor]:
    """The BF16 branch matches nanochat.gpt.Linear's FP32 master-weight cast."""
    if variant not in ("fp32", "bf16", "fp8_eager", "fp8_compile"):
        raise ValueError(f"unknown variant: {variant}")
    dtype = torch.float32 if variant == "fp32" else torch.bfloat16
    x = x_base.to(dtype).detach().requires_grad_(True)
    weight = weight_base.float().detach().clone().requires_grad_(True)
    upstream = grad_base.to(dtype)
    if variant.startswith("fp8"):
        if x.device.type != "cuda":
            raise RuntimeError("FP8 numerics require CUDA")
        linear = nn.Linear(weight.size(1), weight.size(0), bias=False,
                           device=weight.device, dtype=torch.float32)
        linear.weight = nn.Parameter(weight)
        fp8_linear = Float8Linear.from_float(linear)
        module = (torch.compile(fp8_linear, dynamic=False)
                  if variant == "fp8_compile" else fp8_linear)
        output = module(x)
        weight = linear.weight
    else:
        # Cast the master weight in the BF16 branch exactly as GPT.Linear does.
        output = F.linear(x, weight if variant == "fp32" else weight.to(dtype))
    output.backward(upstream)
    if weight.grad is None or x.grad is None:
        raise RuntimeError(f"{variant} did not produce both input and weight gradients")
    return {
        "forward": output.detach().float(),
        "grad_input": x.grad.detach().float(),
        "grad_weight": weight.grad.detach().float(),
    }


def error_stats(
    actual: torch.Tensor, reference: torch.Tensor, *, max_stat_elements: int = 65536,
) -> dict:
    if actual.shape != reference.shape:
        raise ValueError("result shape differs from the FP32 reference")
    if max_stat_elements < 1:
        raise ValueError("max_stat_elements must be positive")
    actual = actual.float()
    reference = reference.float()
    finite = torch.isfinite(actual) & torch.isfinite(reference)
    nonfinite = finite.numel() - int(finite.sum().item())
    if nonfinite:
        return {"elements": actual.numel(), "nonfinite": nonfinite,
                "rms_relative": None, "cosine": None,
                "abs_p50_sampled": None, "abs_p99_sampled": None,
                "abs_max": None, "sampled_elements": 0}
    difference = (actual - reference).abs()
    reference_rms = reference.square().mean().sqrt()
    rms_difference = difference.square().mean().sqrt()
    denominator = reference_rms.clamp_min(1e-12)
    actual_norm = torch.linalg.vector_norm(actual)
    reference_norm = torch.linalg.vector_norm(reference)
    if actual_norm == 0 and reference_norm == 0:
        cosine = 1.0
    elif actual_norm == 0 or reference_norm == 0:
        cosine = 0.0
    else:
        cosine = float(F.cosine_similarity(actual.reshape(1, -1),
                                           reference.reshape(1, -1)).item())
    flat = difference.reshape(-1)
    sample = flat[::max(1, math.ceil(flat.numel() / max_stat_elements))]
    quantiles = torch.quantile(sample, torch.tensor(QUANTILES, device=sample.device))
    return {
        "elements": actual.numel(), "nonfinite": 0,
        "reference_rms": float(reference_rms.item()),
        "rms_relative": float((rms_difference / denominator).item()),
        "cosine": cosine,
        "abs_p50_sampled": float(quantiles[0].item()),
        "abs_p99_sampled": float(quantiles[1].item()),
        "abs_max": float(difference.max().item()),
        "sampled_elements": sample.numel(),
    }


def fp8_diagnostics(x: torch.Tensor, weight: torch.Tensor,
                    grad_output: torch.Tensor) -> dict:
    operands = {
        "input": x.to(torch.bfloat16),
        "weight": weight.float(),
        "grad_output": grad_output.to(torch.bfloat16),
    }
    return {name: tensorwise_scale_diagnostics(value, FP8_DTYPES[name])
            for name, value in operands.items()}


def load_thresholds(path: Path) -> dict:
    thresholds = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(thresholds, dict) or thresholds.get("version") != 1:
        raise ValueError("thresholds must be an object with version=1")
    for key in ("max_rms_relative", "min_cosine"):
        values = thresholds.get(key)
        if not isinstance(values, dict) or set(values) != set(OUTPUTS):
            raise ValueError(f"{key} must define forward, grad_input and grad_weight")
        for name, value in values.items():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError(f"{key}.{name} must be finite")
            if key == "max_rms_relative" and value < 0:
                raise ValueError(f"{key}.{name} must be nonnegative")
            if key == "min_cosine" and not -1 <= value <= 1:
                raise ValueError(f"{key}.{name} must be between -1 and 1")
    for key in ("max_saturated_fraction", "max_nonzero_underflow_fraction"):
        if key in thresholds:
            value = thresholds[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{key} must be between 0 and 1")
    return thresholds


def judge_case(case: dict, thresholds: dict | None) -> list[str]:
    failures = []
    for variant, comparisons in case["comparisons"].items():
        for output_name, stats in comparisons.items():
            if stats["nonfinite"]:
                failures.append(f"{variant}.{output_name}: nonfinite={stats['nonfinite']}")
                continue
            if thresholds is None or not variant.startswith("fp8"):
                continue
            if stats["rms_relative"] > thresholds["max_rms_relative"][output_name]:
                failures.append(f"{variant}.{output_name}: rms_relative exceeded threshold")
            if stats["cosine"] < thresholds["min_cosine"][output_name]:
                failures.append(f"{variant}.{output_name}: cosine below threshold")
    for name, diagnostics in case.get("scale_diagnostics", {}).items():
        if (diagnostics["input_nonfinite"] or
                not diagnostics["scale_finite_positive"] or
                diagnostics["nonfinite_quantized"]):
            failures.append(f"{name}: invalid FP8 scale or quantized values")
        if (thresholds is not None and diagnostics["saturated_fraction"] is not None
                and "max_saturated_fraction" in thresholds and
                diagnostics["saturated_fraction"] > thresholds["max_saturated_fraction"]):
            failures.append(f"{name}: saturated fraction exceeded threshold")
        if (thresholds is not None and
                diagnostics["nonzero_underflow_fraction"] is not None and
                "max_nonzero_underflow_fraction" in thresholds and
                diagnostics["nonzero_underflow_fraction"] >
                thresholds["max_nonzero_underflow_fraction"]):
            failures.append(f"{name}: underflow fraction exceeded threshold")
    return failures


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    os.replace(staged, path)


def measure(args: argparse.Namespace) -> dict:
    if args.seed < 0 or args.device_batch_size < 1 or args.max_stat_elements < 1:
        raise ValueError("seed must be nonnegative and sizes must be positive")
    if args.max_shapes is not None and args.max_shapes < 1:
        raise ValueError("max_shapes must be positive")
    scenarios = tuple(item.strip() for item in args.scenarios.split(","))
    if not scenarios or len(set(scenarios)) != len(scenarios) or any(
        item not in SCENARIOS for item in scenarios
    ):
        raise ValueError(f"scenarios must be distinct members of {SCENARIOS}")
    config = load_model_config(args.model_config)
    if config.sequence_len < 1:
        raise ValueError("model sequence_len must be positive")
    all_shapes = eligible_shapes(config)
    if not all_shapes:
        raise ValueError("FP8 requested but the model has no eligible Linear layer")
    shapes = all_shapes[:args.max_shapes] if args.max_shapes else all_shapes
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if not args.control_only and device.type != "cuda":
        raise RuntimeError("FP8 measurement requires CUDA; use --control-only on CPU")
    precision = resolve_precision_policy(
        device, ("float32" if args.control_only and device.type == "cpu"
                 and getattr(args, "compute_dtype", None) is None
                 else getattr(args, "compute_dtype", None)),
        strict_fp32=bool(getattr(args, "strict_fp32", False)),
    )
    if not args.control_only and precision.dtype != torch.bfloat16:
        raise RuntimeError("FP8 measurement requires bfloat16 on the selected device")
    # compute_init chooses 'high' on CUDA; this reference must avoid TF32.
    torch.set_float32_matmul_precision("highest")
    thresholds = load_thresholds(args.thresholds) if args.thresholds else None
    rows = args.device_batch_size * config.sequence_len
    variants = ["bf16"]
    if not args.control_only:
        variants.append("fp8_eager")
        if not args.no_compile:
            variants.append("fp8_compile")
    report = {
        "schema_version": 1, "status": "running",
        "acceptance_scope": "single_device_linear_numerics_only",
        "full_training_acceptance": False,
        "input_source": "fixed_seed_synthetic_inputs_and_weights_real_model_shapes",
        "environment": {
            "platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "compute_capability": list(torch.cuda.get_device_capability(device))
            if device.type == "cuda" else None,
            "compute_dtype": str(precision.dtype),
            "precision_policy": precision.as_dict(),
            "fp32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "model_config": asdict(config),
        "model_config_sha256": hashlib.sha256(args.model_config.read_bytes()).hexdigest(),
        "thresholds_sha256": hashlib.sha256(args.thresholds.read_bytes()).hexdigest()
        if args.thresholds else None,
        "rows": rows,
        "scenarios": list(scenarios), "shape_count_expected": len(all_shapes),
        "shape_count_measured": len(shapes), "shape_filter": "Base: both dims % 16 == 0 and min >= 128",
        "eligible_module_count_expected": sum(len(shape["modules"]) for shape in all_shapes),
        "eligible_module_count_measured": sum(len(shape["modules"]) for shape in shapes),
        "recipe": "tensorwise" if not args.control_only else None,
        "variants": ["fp32_reference", *variants],
        "thresholds": thresholds, "cases": [],
        "failures": [],
    }
    for shape_index, shape in enumerate(shapes):
        for scenario_index, scenario in enumerate(scenarios):
            seed = args.seed + shape_index * 1_000_003 + scenario_index * 9_176
            x, weight, grad_output = make_case(
                rows, shape["in_features"], shape["out_features"], scenario,
                seed=seed, device=device,
            )
            try:
                reference = run_variant(x, weight, grad_output, "fp32")
            except Exception as error:
                raise RuntimeError(
                    f"FP32 reference failed for {shape['modules']} scenario={scenario}: {error}"
                ) from error
            case = {**shape, "scenario": scenario, "seed": seed, "comparisons": {}}
            if not args.control_only:
                case["scale_diagnostics"] = fp8_diagnostics(x, weight, grad_output)
            for variant in variants:
                try:
                    actual = run_variant(x, weight, grad_output, variant)
                except Exception as error:
                    raise RuntimeError(
                        f"{variant} failed for {shape['modules']} scenario={scenario}: {error}"
                    ) from error
                case["comparisons"][variant] = {
                    name: error_stats(actual[name], reference[name],
                                      max_stat_elements=args.max_stat_elements)
                    for name in OUTPUTS
                }
                del actual
            case["failures"] = judge_case(case, thresholds)
            report["failures"].extend(
                f"{','.join(shape['modules'])}/{scenario}: {failure}"
                for failure in case["failures"]
            )
            report["cases"].append(case)
            del reference, x, weight, grad_output
            if device.type == "cuda":
                torch.cuda.empty_cache()
    partial = (len(shapes) != len(all_shapes) or set(scenarios) != set(SCENARIOS)
               or args.no_compile)
    if report["failures"]:
        report["status"] = "failed"
    elif args.control_only:
        report["status"] = "control_only"
    elif partial:
        report["status"] = "partial"
    elif thresholds is None:
        report["status"] = "measurement_only"
    else:
        report["status"] = "numeric_thresholds_passed_single_device"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True,
                        help="JSON GPTConfig object, or an object with model_config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path,
                        help="pre-registered version 1 numerical acceptance thresholds")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--compute-dtype", choices=("auto", "bfloat16", "float16", "float32"), default=None)
    parser.add_argument("--strict-fp32", action="store_true")
    parser.add_argument("--device-batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--max-shapes", type=int, help="smoke-test only; cannot pass acceptance")
    parser.add_argument("--max-stat-elements", type=int, default=65536)
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--no-compile", action="store_true",
                        help="smoke-test only; cannot pass acceptance")
    args = parser.parse_args(argv)
    try:
        report = measure(args)
    except Exception as error:
        report = {"schema_version": 1, "status": "error",
                  "error_type": type(error).__name__, "error": str(error)}
    _write_report(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "failures": report.get("failures", []),
                      "error": report.get("error")}, allow_nan=False))
    if report["status"] in ("failed", "error"):
        return 1
    if args.thresholds and report["status"] != "numeric_thresholds_passed_single_device":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
