"""Compare an uninterrupted BASE run with a real-data crash and process resume."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from nanochat.checkpoint_manager import find_last_step, load_checkpoint_with_tokenizer


CRASH_AFTER_CHECKPOINT_TWO = """
import os, runpy
from nanochat import checkpoint_manager
publish = checkpoint_manager.publish_checkpoint_labels
def crash(directory, step, *args, **kwargs):
    result = publish(directory, step, *args, **kwargs)
    if step == 2:
        os._exit(75)
    return result
checkpoint_manager.publish_checkpoint_labels = crash
runpy.run_module('scripts.base_train', run_name='__main__')
"""


def compare_values(left, right, path=""):
    """Return exact mismatch paths and the largest tensor absolute error."""
    if type(left) is not type(right):
        return [path or "<root>"], None, 0
    if isinstance(left, torch.Tensor):
        if left.dtype != right.dtype or left.shape != right.shape:
            return [path or "<root>"], None, 1
        if torch.equal(left, right):
            return [], 0.0, 1
        difference = (left.float() - right.float()).abs().max().item()
        return [path or "<root>"], difference, 1
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return [path or "<root>"], None, 0
        results = [compare_values(left[key], right[key], f"{path}.{key}") for key in left]
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return [path or "<root>"], None, 0
        results = [compare_values(a, b, f"{path}[{i}]") for i, (a, b) in enumerate(zip(left, right))]
    else:
        return ([] if left == right else [path or "<root>"]), None, 0
    return ([item for paths, _, _ in results for item in paths],
            max((value for _, value, _ in results if value is not None), default=None),
            sum(count for _, _, count in results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compute-dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--compare-only", action="store_true",
                        help="Recheck existing completed runs without repeating training")
    args = parser.parse_args(argv)
    if args.work.exists() and not args.compare_only:
        parser.error(f"Work directory already exists: {args.work}")
    if not args.work.exists() and args.compare_only:
        parser.error(f"Work directory does not exist: {args.work}")
    roots = {name: args.work / name for name in ("full", "resumed")}
    if args.compare_only:
        outcomes = json.loads((args.work / "comparison.json").read_text(encoding="utf-8"))["runs"]
    else:
        args.work.mkdir(parents=True)
        for root in roots.values():
            root.mkdir()
            shutil.copytree(args.tokenizer_dir, root / "tokenizer")
        options = [
            "--dataset-path", str(args.dataset_path), f"--device-type={args.device}", "--training-mode=single",
            f"--compute-dtype={args.compute_dtype}", "--attention-backend=sdpa",
            "--depth=2", "--aspect-ratio=64", "--head-dim=64", "--attention=mha",
            "--text-profile=plain", "--max-seq-len=128", "--ffn-align=64",
            "--device-batch-size=1", "--total-batch-size=256", "--num-iterations=4",
            "--packing-buffer-size=4", "--independent-documents", "--track-packed-refs",
            "--eval-every=2", "--eval-tokens=256", "--core-metric-every=-1",
            "--sample-every=-1", "--save-every=1", "--model-tag=trajectory",
            "--model-seed=123", "--data-shuffle-seed=321", "--warmup-steps=2",
            "--warmdown-ratio=.5", "--weight-decay=0", "--attention-dropout=.2",
            "--tokenized-cache-dir", str(args.work / "token_cache"),
            "--cuda-graph=off", "--compile-projection=off", "--compile-rmsnorm=off",
            "--tune-gemm=off", "--grouped-gemm=off", "--moe-fusion=off", "--fused-ce=off",
        ]
        if args.compute_dtype == "float32":
            options.append("--strict-fp32")
        outcomes = {}
        for name, extra, hook, expected in (
            ("full", (), False, 0),
            ("crash_after_two", (), True, 75),
            ("resume", ("--resume-from-step=2",), False, 0),
        ):
            root = roots["full" if name == "full" else "resumed"]
            command = [sys.executable, "-c", CRASH_AFTER_CHECKPOINT_TWO] if hook else [
                sys.executable, "-m", "scripts.base_train"]
            env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), NANOCHAT_OFFLINE="1",
                       WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            log = args.work / f"{name}.log"
            with log.open("x", encoding="utf-8") as stream:
                completed = subprocess.run([*command, *options, *extra], cwd=Path(__file__).resolve().parents[1],
                                           env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=1800)
            outcomes[name] = {"exit_code": completed.returncode, "log": str(log)}
            if completed.returncode != expected:
                raise RuntimeError(f"{name} exited {completed.returncode}, expected {expected}; see {log}")
            if name == "crash_after_two":
                directory = root / "base_checkpoints" / "trajectory"
                if find_last_step(directory, purpose="resume") != 2:
                    raise RuntimeError("Interrupted run did not publish resumable step 2")

    checkpoints = [load_checkpoint_with_tokenizer(
        root / "base_checkpoints" / "trajectory", 4, torch.device("cpu"), load_optimizer=True,
    ) for root in roots.values()]
    model, optimizer, metadata, tokenizer = zip(*checkpoints)
    model_diffs, model_max, model_tensors = compare_values(*model)
    optim_diffs, optim_max, optim_tensors = compare_values(*optimizer)
    data_diffs, _, _ = compare_values(metadata[0]["dataloader"], metadata[1]["dataloader"])
    # Elapsed wall time is an observation, not restorable training state.
    loop_states = [{key: value for key, value in item["loop_state"].items()
                    if key != "cumulative_update_seconds"} for item in metadata]
    loop_diffs, _, _ = compare_values(*loop_states)
    validation_diffs, _, _ = compare_values(metadata[0].get("validation_details"),
                                             metadata[1].get("validation_details"))
    result = {
        "dataset_path": str(args.dataset_path), "source": "real LCCC accepted train split",
        "device": args.device, "compute_dtype": args.compute_dtype,
        "planned_updates": 4, "interruption_step": 2, "checkpoint_step": 4,
        "runs": outcomes, "model_tensor_count": model_tensors, "optimizer_tensor_count": optim_tensors,
        "model_mismatches": model_diffs, "optimizer_mismatches": optim_diffs,
        "dataloader_mismatches": data_diffs, "loop_state_mismatches": loop_diffs,
        "validation_mismatches": validation_diffs,
        "model_max_abs_error": model_max, "optimizer_max_abs_error": optim_max,
        "tokenizer_same": metadata[0]["tokenizer"]["sha256"] == metadata[1]["tokenizer"]["sha256"],
        "excluded_wall_time_seconds": [item["loop_state"].get("cumulative_update_seconds")
                                       for item in metadata],
        "bitwise_equal": not any((model_diffs, optim_diffs, data_diffs, loop_diffs, validation_diffs)),
    }
    output = args.work / ("comparison_rechecked.json" if args.compare_only else "comparison.json")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    if not result["bitwise_equal"]:
        raise RuntimeError("Uninterrupted and resumed BASE states differ; see comparison.json")


if __name__ == "__main__":
    main()
