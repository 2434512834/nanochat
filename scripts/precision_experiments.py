"""Plan or run matched BASE precision experiments on one CUDA device."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


VARIANTS = (
    ("P01", "FP32", ("--compute-dtype=float32", "--fp32-matmul-mode=strict")),
    ("P02", "BF16", ("--compute-dtype=bfloat16",)),
    ("P03", "FP8", ("--compute-dtype=bfloat16", "--fp8", "--fp8-recipe=tensorwise")),
    ("P04", "FP32-TF32", ("--compute-dtype=float32", "--fp32-matmul-mode=tf32")),
)


def collect_metrics(root, metrics):
    events = []
    for path in root.rglob("events.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            events.append(json.loads(line))
    updates = sorted((row for row in events if row.get("event") == "update"),
                     key=lambda row: row.get("step", -1))
    validations = sorted((row for row in events if row.get("event") == "context_validation"),
                         key=lambda row: row.get("step", -1))
    if updates:
        last = updates[-1]
        metrics["training_loss"] = last.get("loss_per_target")
        metrics["tokens_per_second"] = (last.get("nominal_tokens") / last["step_seconds"]
                                        if last.get("step_seconds") else None)
        metrics["step_seconds"] = last.get("step_seconds")
        metrics["peak_vram_bytes"] = max((row.get("allocated") or 0 for row in updates), default=None)
        metrics["gpu_utilization"] = last.get("gpu_utilization")
        metrics["gradient_norm"] = (last.get("gradient_stats") or {}).get("global_grad_norm")
        metrics["nonfinite_events"] = sum(int(row.get("nonfinite_events", 0)) for row in updates)
    if validations:
        metrics["validation_bpb"] = validations[-1].get("bpb")
    checkpoints = sorted(root.rglob("meta_*.json"))
    if checkpoints:
        metadata = json.loads(checkpoints[-1].read_text(encoding="utf-8"))
        metrics["fp8_linear_count"] = (metadata.get("precision_report") or {}).get("actual_linear_fp8_count")
        preflight = (metadata.get("training_policy") or {}).get("fp8_preflight") or {}
        diagnostics = list((preflight.get("diagnostics") or {}).values())
        if diagnostics:
            metrics["fp8_forward_error"] = max(row["forward"]["max_abs_error"] for row in diagnostics)
            metrics["fp8_backward_error"] = max(
                row[key]["max_abs_error"] for row in diagnostics for key in ("grad_input", "grad_weight"))
            for key, source in (("e4m3_saturated_fraction", "e4m3_activation_scale"),
                                ("e5m2_saturated_fraction", "e5m2_output_gradient_scale")):
                metrics[key] = max((row.get(source) or {}).get("saturated_fraction") or 0 for row in diagnostics)
    return metrics


def plan(dataset_path, output_dir, *, steps, batch_tokens, seed, common_args=()):
    if steps < 1 or batch_tokens < 1 or seed < 0:
        raise ValueError("steps and batch_tokens must be positive, seed nonnegative")
    if not dataset_path.is_dir():
        raise ValueError(f"dataset directory is unavailable: {dataset_path}")
    blocked = ("--compute-dtype", "--strict-fp32", "--fp32-matmul-mode", "--fp8",
               "--fp8-recipe", "--model-tag", "--model-seed", "--data-shuffle-seed",
               "--num-iterations", "--total-batch-size", "--dataset-path", "--device-type")
    if any(arg.split("=", 1)[0] in blocked for arg in common_args):
        raise ValueError("common_args must not override the matched precision or budget controls")
    rows = []
    for code, name, precision in VARIANTS:
        rows.append({
            "id": code, "precision": name, "status": "NOT_RUN",
            "base_dir": str((output_dir / code).resolve()),
            "command": [sys.executable, "-m", "scripts.base_train", "--device-type=cuda",
                        f"--dataset-path={dataset_path.resolve()}", f"--num-iterations={steps}",
                        f"--total-batch-size={batch_tokens}", f"--model-seed={seed}",
                        f"--data-shuffle-seed={seed}", f"--model-tag=precision-{code.lower()}",
                        *precision, *common_args],
            "metrics": {key: None for key in (
                "training_loss", "validation_loss", "validation_bpb", "tokens_per_second",
                "step_seconds", "peak_vram_bytes", "gpu_utilization", "gradient_norm",
                "nonfinite_events", "parameter_update_difference", "resume_consistency",
                "fp8_linear_count", "fp8_forward_error", "fp8_backward_error",
                "e4m3_saturated_fraction", "e5m2_saturated_fraction", "fp8_gemm_speedup")},
        })
    return {"dataset_path": str(dataset_path.resolve()), "steps": steps,
            "batch_tokens": batch_tokens, "seed": seed, "runs": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--common-arg", action="append", default=[], help="repeat as --common-arg=--depth=4")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = plan(args.dataset_path, args.output_dir, steps=args.steps,
                        batch_tokens=args.batch_tokens, seed=args.seed, common_args=args.common_arg)
    except ValueError as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "precision_experiments.json"
    if path.exists():
        parser.error(f"choose a fresh output directory: {path} already exists")
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.execute:
        for row in manifest["runs"]:
            root = Path(row["base_dir"])
            root.mkdir(parents=True, exist_ok=True)
            with (root / "train.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(row["command"], env={**os.environ, "NANOCHAT_BASE_DIR": str(root)},
                                        stdout=log, stderr=subprocess.STDOUT, check=False)
            row["status"] = "COMPLETED" if result.returncode == 0 else "FAILED"
            row["exit_code"] = result.returncode
            row["metrics"] = collect_metrics(root, row["metrics"])
            path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            if result.returncode:
                raise SystemExit(result.returncode)
    print(path)


if __name__ == "__main__":
    main()
