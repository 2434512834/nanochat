"""
Unified evaluation script for base models.

Supports three evaluation modes (comma-separated):
  --eval core    : CORE metric (accuracy on ICL tasks)
  --eval bpb     : Bits per byte on train/val splits
  --eval sample  : Generate samples from the model

Select evaluation modes explicitly with --eval.

Examples:

    # Evaluate a nanochat model (e.g. d24) using 8 GPUs
    torchrun --nproc_per_node=8 -m tasks.base.base_eval --model-tag d24 --device-batch-size=16

    # Quick/approximate evaluation using a single GPU
    python -m tasks.base.base_eval --model-tag d24 --device-batch-size=16 --max-per-task=100 --split-tokens=524288
"""

import argparse
import csv
import json
import os
import random
import time
from collections.abc import Mapping
from typing import Any

import yaml

from nanochat.runtime.checkpoint_manager import load_model, parse_checkpoint_step
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init, print0
from tasks.base.core_eval import evaluate_task
from nanochat.data_loaders.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.data_loaders.dataset import list_parquet_files, select_parquet_paths
from nanochat.fingerprints import content_file_entries, content_file_set_fingerprint_from_entries
from chat.engine import Engine, fit_bos_sample
from tasks.eval_artifacts import (
    atomic_write_json,
    atomic_write_text,
    checkpoint_report_filename,
    ensure_distinct_paths,
    report_identity_fields,
    resolved_checkpoint_from_meta,
    validate_output_target,
)
from tasks.loss_eval import evaluate_bpb, get_token_bytes_for_tokenizer
from tasks.p0_manifest import verify_manifest
from nanochat.runtime.paths import get_base_dir
from nanochat.runtime.schedules import eval_steps_for_token_budget

# -----------------------------------------------------------------------------
# CORE evaluation

BASE_EVAL_SCHEMA = "nanochat.base_eval.v1"


def _aggregate_core_calibration(
    task_metrics: Mapping[str, Mapping[str, Any]],
    num_bins: int,
) -> dict[str, Any]:
    if not task_metrics:
        return {
            "schema": "nanochat.core_calibration.v1",
            "confidence_scope": "softmax_of_negative_mean_continuation_nll_for_mc_and_schema",
            "num_bins": num_bins,
            "supported_tasks": 0,
            "supported_examples": 0,
            "tasks": {},
            "aggregate": None,
        }
    supported_examples = sum(metrics["examples"] for metrics in task_metrics.values())
    macro_keys = (
        "calibration_ece",
        "brier_score",
        "aurc",
        "overconfident_error_rate",
        "confidence_mean",
    )
    aggregate = {}
    for key in macro_keys:
        aggregate[f"macro_{key}"] = sum(metrics[key] for metrics in task_metrics.values()) / len(
            task_metrics
        )
        aggregate[f"example_weighted_task_{key}"] = (
            sum(metrics[key] * metrics["examples"] for metrics in task_metrics.values())
            / supported_examples
        )
    return {
        "schema": "nanochat.core_calibration.v1",
        "confidence_scope": "softmax_of_negative_mean_continuation_nll_for_mc_and_schema",
        "num_bins": num_bins,
        "supported_tasks": len(task_metrics),
        "supported_examples": supported_examples,
        "tasks": task_metrics,
        "aggregate": aggregate,
    }


def evaluate_core(
    model: Any,
    tokenizer: Any,
    device: Any,
    max_per_task: int = -1,
    calibration_bins: int = 10,
) -> dict[str, Any]:
    """
    Evaluate a base model on the CORE benchmark.
    Returns dict with results, centered_results, and core_metric.
    """
    base_dir = get_base_dir()
    eval_bundle_dir = os.path.join(base_dir, "eval_bundle")
    if not os.path.exists(eval_bundle_dir):
        raise FileNotFoundError(f"CORE evaluation data not found: {eval_bundle_dir}")

    config_path = os.path.join(eval_bundle_dir, "core.yaml")
    data_base_path = os.path.join(eval_bundle_dir, "eval_data")
    eval_meta_data = os.path.join(eval_bundle_dir, "eval_meta_data.csv")

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    tasks = config["icl_tasks"]

    # Load random baseline values
    random_baselines = {}
    with open(eval_meta_data, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            task_name = row["Eval Task"]
            random_baseline = row["Random baseline"]
            random_baselines[task_name] = float(random_baseline)

    # Evaluate each task
    results = {}
    centered_results = {}
    calibration_results = {}
    for task in tasks:
        start_time = time.time()
        label = task["label"]
        task_meta = {
            "task_type": task["icl_task_type"],
            "dataset_uri": task["dataset_uri"],
            "num_fewshot": task["num_fewshot"][0],
            "continuation_delimiter": task.get("continuation_delimiter", " "),
        }
        print0(
            f"Evaluating: {label} ({task_meta['num_fewshot']}-shot, type: {task_meta['task_type']})... ",
            end="",
        )

        data_path = os.path.join(data_base_path, task_meta["dataset_uri"])
        with open(data_path, encoding="utf-8") as f:
            data = [json.loads(line.strip()) for line in f]

        # Shuffle for consistent subsampling when using max_per_task
        shuffle_rng = random.Random(1337)
        shuffle_rng.shuffle(data)
        if max_per_task > 0:
            data = data[:max_per_task]

        task_result = evaluate_task(
            model,
            tokenizer,
            data,
            device,
            task_meta,
            return_details=True,
            calibration_bins=calibration_bins,
        )
        accuracy = task_result["accuracy"]
        results[label] = accuracy
        if task_result["calibration"] is not None:
            calibration_results[label] = task_result["calibration"]
        random_baseline = random_baselines[label]
        centered_result = (accuracy - 0.01 * random_baseline) / (1.0 - 0.01 * random_baseline)
        centered_results[label] = centered_result
        elapsed = time.time() - start_time
        calibration_suffix = ""
        if task_result["calibration"] is not None:
            calibration_suffix = (
                f" | ECE: {task_result['calibration']['calibration_ece']:.4f}"
                f" | Brier: {task_result['calibration']['brier_score']:.4f}"
            )
        print0(
            f"accuracy: {accuracy:.4f} | centered: {centered_result:.4f}"
            f"{calibration_suffix} | time: {elapsed:.2f}s"
        )

    core_metric = sum(centered_results.values()) / len(centered_results)
    calibration = _aggregate_core_calibration(calibration_results, calibration_bins)
    return {
        "results": results,
        "centered_results": centered_results,
        "core_metric": core_metric,
        "calibration": calibration,
    }


# -----------------------------------------------------------------------------
# Report helpers


def resolve_output_path(path, resolved_checkpoint):
    if path != "auto":
        return path
    base_dir = get_base_dir()
    filename = checkpoint_report_filename("base_eval", resolved_checkpoint)
    return os.path.join(base_dir, "base_eval", filename)


def bpb_input_contract(split_paths, data_dir, *, heldout=False):
    fingerprints = {}
    file_contracts = {}
    for split_name, paths in split_paths.items():
        entries = content_file_entries(paths, root=data_dir)
        metric_split = "heldout" if heldout else split_name
        fingerprints[metric_split] = content_file_set_fingerprint_from_entries(entries)
        for entry in entries:
            file_contracts[os.path.join(data_dir, entry["relative_path"])] = {
                "bytes": entry["bytes"], "sha256": entry["sha256"],
            }
    return fingerprints, file_contracts


def build_base_eval_report(
    args,
    meta,
    sequence_len,
    eval_modes,
    core_results,
    bpb_results,
    samples,
    unconditioned_samples,
    *,
    device_type,
    manifest_info=None,
    heldout_bpb=None,
    bpb_counts=None,
    bpb_data_fingerprints=None,
    bpb_runtime=None,
):
    metrics = {}
    if core_results is not None:
        metrics["core_metric"] = core_results["core_metric"]
        for label, accuracy in core_results["results"].items():
            metric_name = f"core.{label}.accuracy"
            metrics[metric_name] = accuracy
        for label, calibration in core_results["calibration"]["tasks"].items():
            for name in ("calibration_ece", "brier_score", "aurc", "overconfident_error_rate"):
                metrics[f"core.{label}.{name}"] = calibration[name]
        aggregate = core_results["calibration"]["aggregate"]
        if aggregate is not None:
            for name, value in aggregate.items():
                metrics[f"core.calibration.{name}"] = value
    if bpb_results:
        for split_name, bpb in bpb_results.items():
            metrics[f"{split_name}_bpb"] = bpb
        if "train" in bpb_results and "val" in bpb_results:
            metrics["generalization_gap_bpb"] = bpb_results["val"] - bpb_results["train"]
    if samples:
        metrics["conditioned_sample_count"] = len(samples)
    if unconditioned_samples:
        metrics["unconditioned_sample_count"] = len(unconditioned_samples)

    suite_config = {
        "eval_modes": sorted(eval_modes),
        "core": {
            "max_per_task": args.max_per_task,
            "calibration_bins": args.calibration_bins,
            "confidence_scope": "softmax_of_negative_mean_continuation_nll_for_mc_and_schema",
        },
        "bpb": {
            "sequence_len": sequence_len,
            "device_batch_size": args.device_batch_size,
            "split_tokens": args.split_tokens,
            "splits": ["train", "val"],
            "data_dir": args.data_dir or None,
        },
    }
    inference_config = {
        "seed": args.seed,
        "conditioned_sampling": {
            "temperature": 0.0,
            "max_new_tokens": 16,
            "context_policy": "keep_bos_and_prompt_suffix_then_cap_generation",
            "num_samples": 1,
            "seed_strategy": "base_seed_plus_prompt_index",
        },
        "unconditioned_sampling": {
            "temperature": 1.0,
            "max_new_tokens": 128,
            "context_policy": "cap_generation_to_model_context",
            "num_samples": 8,
            "seed": args.seed,
        },
    }
    if heldout_bpb is not None:
        suite_config["bpb"].update(
            {"splits": ["heldout"], "data_dir": None, **heldout_bpb}
        )
    if bpb_data_fingerprints is not None:
        suite_config["bpb"].update({
            "data_dir": None,
            "data_fingerprints": bpb_data_fingerprints,
        })
        inference_config["bpb"] = bpb_runtime
    identity = report_identity_fields(
        meta,
        seed=args.seed,
        suite_config=suite_config,
        inference_config=inference_config,
        eval_suite_fingerprint=(
            manifest_info["eval_suite_fingerprint"] if manifest_info is not None else None
        ),
    )
    report = {
        "schema": BASE_EVAL_SCHEMA,
        **identity,
        "eval_modes": sorted(eval_modes),
        "config": {
            "sequence_len": sequence_len,
            "device_batch_size": args.device_batch_size,
            "max_per_task": args.max_per_task,
            "calibration_bins": args.calibration_bins,
            "split_tokens": args.split_tokens,
            "device_type": device_type,
            "data_dir": args.data_dir,
            "seed": args.seed,
        },
        "metrics": metrics,
        "core": core_results,
        "bpb": bpb_results,
        "samples": {
            "conditioned": samples,
            "unconditioned": unconditioned_samples,
        },
    }
    if manifest_info is not None:
        report["manifest"] = manifest_info
    if heldout_bpb is not None:
        report["heldout_bpb"] = heldout_bpb
    if bpb_counts:
        report["bpb_counts"] = bpb_counts
    return report


# -----------------------------------------------------------------------------
# Main


def main():
    parser = argparse.ArgumentParser(description="Base model evaluation")
    parser.add_argument(
        "--eval",
        type=str,
        required=True,
        help="Comma-separated evaluations to run: core,bpb,sample",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="base",
        choices=["base", "mid"],
        help="Checkpoint source to evaluate",
    )
    parser.add_argument(
        "--model-tag",
        type=str,
        default=None,
        help="nanochat model tag to identify the checkpoint directory",
    )
    parser.add_argument(
        "--step",
        type=parse_checkpoint_step,
        default=None,
        help="Model step to load (default = last; use 'best' for model_best.pt)",
    )
    parser.add_argument(
        "--max-per-task", type=int, default=-1, help="Max examples per CORE task (-1 = all)"
    )
    parser.add_argument(
        "--calibration-bins",
        type=int,
        default=10,
        help="equal-width bins for CORE top-label ECE/Brier diagnostics",
    )
    parser.add_argument(
        "--device-batch-size", type=int, default=32, help="Per-device batch size for BPB evaluation"
    )
    parser.add_argument(
        "--split-tokens",
        type=int,
        default=40 * 524288,
        help="Number of tokens to evaluate per split for BPB",
    )
    parser.add_argument(
        "--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)"
    )
    parser.add_argument("--seed", type=int, default=42, help="evaluation sampling seed")
    parser.add_argument(
        "--p0-manifest",
        type=str,
        default="",
        help="verified frozen P0 suite manifest recorded in the output",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="",
        help="raw-text parquet directory for BPB train/val evaluation",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Write machine-readable JSON report to this path; use 'auto' for NANOCHAT_BASE_DIR/base_eval",
    )
    parser.add_argument(
        "--heldout-bpb-label",
        help="evaluate only the validation-named shard in a separate held-out corpus",
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON report")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing JSON/CSV output"
    )
    args = parser.parse_args()
    manifest_info = (
        verify_manifest(args.p0_manifest, require_p0_coverage=True) if args.p0_manifest else None
    )

    if args.max_per_task == 0 or args.max_per_task < -1:
        parser.error("--max-per-task must be -1 or positive")
    if args.calibration_bins < 1:
        parser.error("--calibration-bins must be positive")
    if args.device_batch_size <= 0:
        parser.error("--device-batch-size must be positive")
    if args.split_tokens <= 0:
        parser.error("--split-tokens must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    # Parse evaluation modes
    eval_modes = {mode.strip() for mode in args.eval.split(",")}
    if args.heldout_bpb_label is not None and (
        eval_modes != {"bpb"} or not args.heldout_bpb_label.strip() or args.p0_manifest
    ):
        parser.error("--heldout-bpb-label requires --eval bpb and a non-empty label, without --p0-manifest")
    if "bpb" in eval_modes and not args.data_dir:
        parser.error("--eval bpb requires --data-dir")
    valid_modes = {"core", "bpb", "sample"}
    invalid = eval_modes - valid_modes
    if invalid:
        parser.error(f"Invalid eval modes: {invalid}. Valid: {valid_modes}")

    # Distributed / precision setup
    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _ddp, ddp_rank, _ddp_local_rank, ddp_world_size, device = compute_init(
        device_type, seed=args.seed
    )
    # Load model and tokenizer
    model, tokenizer, meta = load_model(
        args.source,
        device,
        phase="eval",
        model_tag=args.model_tag,
        step=args.step,
        optimize_for_inference=True,
    )
    resolved_checkpoint = resolved_checkpoint_from_meta(meta)
    sequence_len = meta["model_config"]["sequence_len"]
    token_bytes = get_token_bytes_for_tokenizer(tokenizer, device=device)
    model_name = (
        f"{resolved_checkpoint['source']} {resolved_checkpoint['model_tag']} "
        f"(step {resolved_checkpoint['step']})"
    )
    report_filename = checkpoint_report_filename("base_eval", resolved_checkpoint)
    output_path = resolve_output_path(args.output, resolved_checkpoint) if args.output else None
    output_csv_path = (
        os.path.join(get_base_dir(), "base_eval", os.path.splitext(report_filename)[0] + ".csv")
        if "core" in eval_modes
        else None
    )
    output_targets = {"JSON report": output_path} if output_path is not None else {}
    if output_csv_path is not None:
        output_targets["CORE CSV"] = output_csv_path
    if args.p0_manifest:
        output_targets["P0 manifest input"] = args.p0_manifest
    ensure_distinct_paths(output_targets)
    for output_target in (output_path, output_csv_path):
        if output_target is None:
            continue
        validate_output_target(output_target, overwrite=args.overwrite)

    print0(f"Evaluating model: {model_name}")
    print0(f"Eval modes: {', '.join(sorted(eval_modes))}")

    # Results to log
    core_results = None
    bpb_results = {}
    samples = []
    unconditioned_samples = []

    # --- Sampling ---
    if "sample" in eval_modes:
        print0("\n" + "=" * 80)
        print0("Model Samples")
        print0("=" * 80)
        if ddp_rank == 0:
            prompts = [
                "The capital of France is",
                "The chemical symbol of gold is",
                "If yesterday was Friday, then tomorrow will be",
                "The opposite of hot is",
                "The planets of the solar system are:",
                "My favorite color is",
                "If 5*x + 3 = 13, then x is",
            ]
            engine = Engine(model, tokenizer)
            print0("\nConditioned samples:")
            for prompt_index, prompt in enumerate(prompts):
                tokens = tokenizer(prompt, prepend=tokenizer.get_bos_token_id())
                tokens, sample_budget = fit_bos_sample(tokens, sequence_len, 16)
                sample, _ = engine.generate_batch(
                    tokens,
                    num_samples=1,
                    max_tokens=sample_budget,
                    temperature=0,
                    seed=args.seed + prompt_index,
                )
                sample_str = tokenizer.decode(sample[0])
                print0("-" * 80)
                print0(sample_str)
                samples.append(sample_str)

            print0("\nUnconditioned samples:")
            tokens = tokenizer("", prepend=tokenizer.get_bos_token_id())
            tokens, sample_budget = fit_bos_sample(tokens, sequence_len, 128)
            uncond, _ = engine.generate_batch(
                tokens,
                num_samples=8,
                max_tokens=sample_budget,
                temperature=1.0,
                seed=args.seed,
            )
            for sample in uncond:
                sample_str = tokenizer.decode(sample)
                print0("-" * 80)
                print0(sample_str)
                unconditioned_samples.append(sample_str)

    heldout_bpb = None
    bpb_counts = {}
    bpb_data_fingerprints = None
    # --- BPB evaluation ---
    if "bpb" in eval_modes:
        print0("\n" + "=" * 80)
        print0("BPB Evaluation")
        print0("=" * 80)
        tokens_per_step = args.device_batch_size * sequence_len * ddp_world_size
        steps = eval_steps_for_token_budget(args.split_tokens, tokens_per_step)
        evaluated_tokens = steps * tokens_per_step
        if evaluated_tokens != args.split_tokens:
            print0(
                f"BPB budget requires whole batches: requested {args.split_tokens:,} tokens; "
                f"evaluating {evaluated_tokens:,} tokens across {steps} steps"
            )

        bpb_data_dir = os.path.realpath(args.data_dir)
        explicit_parquet_paths = tuple(
            os.path.realpath(path) for path in list_parquet_files(bpb_data_dir)
        )
        bpb_splits = ("val",) if args.heldout_bpb_label is not None else ("train", "val")
        split_parquet_paths = {
            split_name: tuple(select_parquet_paths(explicit_parquet_paths, split_name))
            for split_name in bpb_splits
        }
        ensure_distinct_paths({
            **output_targets,
            **{f"BPB input {index}": path for index, path in enumerate(explicit_parquet_paths)},
        })
        file_contracts = {}
        if args.output or args.heldout_bpb_label is not None:
            bpb_data_fingerprints, file_contracts = bpb_input_contract(
                split_parquet_paths, bpb_data_dir, heldout=args.heldout_bpb_label is not None,
            )
        if args.heldout_bpb_label is not None:
            heldout_bpb = {
                "label": args.heldout_bpb_label,
                "data_fingerprint": bpb_data_fingerprints["heldout"],
            }
        for split_name in bpb_splits:
            paths = split_parquet_paths[split_name]
            loader = tokenizing_distributed_data_loader_bos_bestfit(
                tokenizer,
                args.device_batch_size,
                sequence_len,
                split_name,
                device=device,
                data_dir=bpb_data_dir,
                parquet_paths=paths,
                parquet_path_weights=(1,) * len(paths),
                file_contracts=file_contracts,
                data_order_seed=args.seed,
            )
            counts = {}
            bpb = evaluate_bpb(model, loader, steps, token_bytes, counts=counts)
            metric_split = "heldout" if heldout_bpb is not None else split_name
            bpb_results[metric_split] = bpb
            bpb_counts[metric_split] = counts
            if heldout_bpb is not None:
                heldout_bpb["evaluated_token_slots"] = counts["input_token_slots"]
            print0(f"{metric_split} bpb: {bpb:.6f}")

    # --- CORE evaluation ---
    if "core" in eval_modes:
        print0("\n" + "=" * 80)
        print0("CORE Evaluation")
        print0("=" * 80)
        core_results = evaluate_core(
            model,
            tokenizer,
            device,
            max_per_task=args.max_per_task,
            calibration_bins=args.calibration_bins,
        )

        # Write CSV output
        if ddp_rank == 0:
            if output_csv_path is None:
                raise RuntimeError("CORE evaluation output path was not initialized")
            csv_lines = [
                f"{'Task':<35}, {'Accuracy':<10}, {'Centered':<10}, {'ECE':<10}, {'Brier':<10}"
            ]
            for label in core_results["results"]:
                acc = core_results["results"][label]
                centered = core_results["centered_results"][label]
                calibration = core_results["calibration"]["tasks"].get(label)
                ece = "" if calibration is None else f"{calibration['calibration_ece']:.6f}"
                brier = "" if calibration is None else f"{calibration['brier_score']:.6f}"
                csv_lines.append(
                    f"{label:<35}, {acc:<10.6f}, {centered:<10.6f}, {ece:<10}, {brier:<10}"
                )
            csv_lines.append(
                f"{'CORE':<35}, {'':<10}, {core_results['core_metric']:<10.6f}, {'':<10}, {'':<10}"
            )
            atomic_write_text(
                output_csv_path,
                "\n".join(csv_lines) + "\n",
                overwrite=args.overwrite,
            )
            print0(f"\nResults written to: {output_csv_path}")
            print0(f"CORE metric: {core_results['core_metric']:.4f}")

    if args.output and ddp_rank == 0:
        report = build_base_eval_report(
            args,
            meta,
            sequence_len,
            eval_modes,
            core_results,
            bpb_results,
            samples,
            unconditioned_samples,
            device_type=device_type,
            manifest_info=manifest_info,
            heldout_bpb=heldout_bpb,
            bpb_counts=bpb_counts,
            bpb_data_fingerprints=bpb_data_fingerprints,
            bpb_runtime={
                "tokenizer_fingerprint": tokenizer.semantic_fingerprint,
                "device_type": device_type,
                "compute_dtype": str(model.compute_dtype),
                "world_size": ddp_world_size,
            } if bpb_data_fingerprints is not None else None,
        )
        atomic_write_json(
            output_path,
            report,
            pretty=args.pretty,
            overwrite=args.overwrite,
        )
        print0(f"\nJSON report written to: {output_path}")

    compute_cleanup()


if __name__ == "__main__":
    main()
