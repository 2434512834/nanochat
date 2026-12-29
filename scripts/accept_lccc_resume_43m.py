"""Compare continuous and process-interrupted 43M BASE training on admitted LCCC."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from nanochat.checkpoint_manager import find_last_step, load_checkpoint_with_tokenizer
from scripts.accept_lccc_resume import compare_values


CRASH_AFTER_SAVE = """
import os, runpy
from nanochat import checkpoint_manager
original = checkpoint_manager.publish_checkpoint_labels
def publish(directory, step, *args, **kwargs):
    result = original(directory, step, *args, **kwargs)
    if step == int(os.environ['NANOCHAT_ACCEPT_INTERRUPT_STEP']):
        os._exit(75)
    return result
checkpoint_manager.publish_checkpoint_labels = publish
runpy.run_module('scripts.base_train', run_name='__main__')
"""


def relative_l2(left, right):
    """Compare all tensor values without hiding mismatched shapes or missing keys."""
    if type(left) is not type(right):
        raise ValueError("Checkpoint state types differ")
    if isinstance(left, torch.Tensor):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError("Checkpoint tensor shape or dtype differs")
        difference = (left.double() - right.double()).square().sum().item()
        reference = left.double().square().sum().item()
        return difference, reference
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Checkpoint state keys differ")
        pairs = [relative_l2(left[key], right[key]) for key in left]
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ValueError("Checkpoint state lengths differ")
        pairs = [relative_l2(a, b) for a, b in zip(left, right)]
    else:
        return 0.0, 0.0
    return sum(item[0] for item in pairs), sum(item[1] for item in pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--interrupt-step", type=int, default=50)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.interrupt_step < args.steps:
        parser.error("Require 0 < interrupt-step < steps")
    if args.work.exists() != args.compare_only:
        parser.error("Work directory must be new, or existing with --compare-only")
    roots = {name: args.work / name for name in ("full", "resumed")}
    tag = "lccc-43m-resume"
    if args.compare_only:
        outcomes = json.loads((args.work / "comparison.json").read_text())["runs"]
    else:
        args.work.mkdir(parents=True)
        for root in roots.values():
            root.mkdir()
            shutil.copytree(args.tokenizer_dir, root / "tokenizer")
        common = [
            "--dataset-path", str(args.dataset_path), "--device-type=cuda", "--training-mode=single",
            "--compute-dtype=bfloat16", "--attention-backend=sdpa", "--depth=8",
            "--aspect-ratio=64", "--head-dim=64", "--attention=mha", "--text-profile=plain",
            "--max-seq-len=1024", "--ffn-align=64", "--device-batch-size=4",
            "--total-batch-size=4096", f"--num-iterations={args.steps}",
            "--independent-documents", "--packing-policy=obfd", "--track-packed-refs",
            "--reject-cross-split-duplicates", "--model-tag=" + tag,
            "--model-seed=42", "--data-shuffle-seed=42", "--warmup-steps=40",
            "--warmdown-ratio=.65", "--final-lr-frac=.05", "--eval-every=100",
            "--eval-tokens=16384", "--core-metric-every=-1", "--sample-every=-1",
            f"--save-every={args.interrupt_step}", "--cuda-graph=off",
            "--compile-projection=off", "--compile-rmsnorm=off", "--tune-gemm=off",
            "--grouped-gemm=off", "--moe-fusion=off", "--fused-ce=off",
            "--tokenized-cache-dir", str(args.work / "token_cache"),
        ]
        outcomes = {}
        for name, root_name, crash, extra, expected in (
            ("full", "full", False, (), 0),
            ("crash", "resumed", True, (), 75),
            ("resume", "resumed", False, (f"--resume-from-step={args.interrupt_step}",), 0),
        ):
            root = roots[root_name]
            command = [sys.executable, "-c", CRASH_AFTER_SAVE] if crash else [
                sys.executable, "-m", "scripts.base_train"]
            env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), NANOCHAT_OFFLINE="1",
                       WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       NANOCHAT_ACCEPT_INTERRUPT_STEP=str(args.interrupt_step))
            env.pop("PYTHONPATH", None)
            log = args.work / f"{name}.log"
            with log.open("x", encoding="utf-8") as stream:
                completed = subprocess.run([*command, *common, *extra], env=env,
                                           cwd=Path(__file__).resolve().parents[1],
                                           stdout=stream, stderr=subprocess.STDOUT, timeout=3600)
            outcomes[name] = {"exit_code": completed.returncode, "log": str(log)}
            if completed.returncode != expected:
                raise RuntimeError(f"{name} exited {completed.returncode}, expected {expected}; see {log}")
            if name == "crash" and find_last_step(root / "base_checkpoints" / tag,
                                                   purpose="resume") != args.interrupt_step:
                raise RuntimeError("Interrupted run did not publish the expected checkpoint")

    loaded = [load_checkpoint_with_tokenizer(
        root / "base_checkpoints" / tag, args.steps, torch.device("cpu"),
        load_optimizer=True,
    ) for root in roots.values()]
    model, optimizer, metadata, tokenizer = zip(*loaded)
    model_diffs, model_max, model_tensors = compare_values(*model)
    optim_diffs, optim_max, optim_tensors = compare_values(*optimizer)
    data_diffs, _, _ = compare_values(metadata[0]["dataloader"], metadata[1]["dataloader"])
    loop = [{key: value for key, value in item["loop_state"].items()
             if key != "cumulative_update_seconds"} for item in metadata]
    loop_diffs, _, _ = compare_values(*loop)
    validation_diffs, _, _ = compare_values(metadata[0].get("validation_details"),
                                             metadata[1].get("validation_details"))
    model_sq, model_ref = relative_l2(*model)
    optim_sq, optim_ref = relative_l2(*optimizer)
    result = {
        "dataset_path": str(args.dataset_path), "model_tag": tag, "planned_updates": args.steps,
        "interruption_step": args.interrupt_step, "runs": outcomes,
        "model_state_elements": sum(value.numel() for value in model[0].values()
                                    if isinstance(value, torch.Tensor)),
        "model_tensor_count": model_tensors, "optimizer_tensor_count": optim_tensors,
        "model_mismatches": model_diffs, "optimizer_mismatches": optim_diffs,
        "dataloader_mismatches": data_diffs, "loop_state_mismatches": loop_diffs,
        "validation_mismatches": validation_diffs,
        "model_max_abs_error": model_max, "optimizer_max_abs_error": optim_max,
        "model_relative_l2_error": (model_sq / model_ref) ** .5 if model_ref else 0.0,
        "optimizer_relative_l2_error": (optim_sq / optim_ref) ** .5 if optim_ref else 0.0,
        "tokenizer_same": metadata[0]["tokenizer"]["sha256"] == metadata[1]["tokenizer"]["sha256"],
        "excluded_wall_time_seconds": [item["loop_state"].get("cumulative_update_seconds")
                                       for item in metadata],
    }
    result["bitwise_equal"] = result["tokenizer_same"] and not any((
        model_diffs, optim_diffs, data_diffs, loop_diffs, validation_diffs))
    output = args.work / ("comparison_rechecked.json" if args.compare_only else "comparison.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if not result["bitwise_equal"]:
        raise RuntimeError("Continuous and resumed 43M states differ; see comparison.json")


if __name__ == "__main__":
    main()
