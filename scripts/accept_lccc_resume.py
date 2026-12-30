"""Compare an uninterrupted BASE run with a real-data crash and process resume."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import struct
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


def compare_state(left, right, path=""):
    """Compare checkpoint trees using exact bytes and FP64 diagnostic norms."""
    mismatches = []
    tensor_count = 0
    finite = True
    maximum = None
    norm_delta = norm_reference = 0.0
    metrics_valid = True

    def mismatch(path, reason):
        mismatches.append({"path": path or "<root>", "reason": reason})

    def norm(tensor):
        return torch.linalg.vector_norm(tensor).item()

    def visit(a, b, path):
        nonlocal tensor_count, finite, maximum, norm_delta, norm_reference, metrics_valid
        if type(a) is not type(b):
            mismatch(path, f"type: {type(a).__name__} != {type(b).__name__}")
            metrics_valid = False
            return
        if isinstance(a, torch.Tensor):
            tensor_count += 1
            if (a.dtype, a.shape, a.layout) != (b.dtype, b.shape, b.layout):
                mismatch(path, f"tensor schema: {a.dtype},{tuple(a.shape)},{a.layout} != "
                               f"{b.dtype},{tuple(b.shape)},{b.layout}")
                metrics_valid = False
                return
            if a.layout != torch.strided:
                mismatch(path, f"unsupported tensor layout: {a.layout}")
                metrics_valid = False
                return
            numerical = a.is_floating_point() or a.is_complex()
            if numerical and not bool(torch.isfinite(a).all() & torch.isfinite(b).all()):
                mismatch(path, "nonfinite tensor values")
                finite = False
                metrics_valid = False
                return
            a, b = a.detach().cpu().contiguous().reshape(-1), b.detach().cpu().contiguous().reshape(-1)
            exact = torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            if not exact:
                mismatch(path, "tensor bytes differ")
            if numerical and a.numel():
                dtype = torch.complex128 if a.is_complex() else torch.float64
                a = a.to(dtype)
                norm_reference = math.hypot(norm_reference, norm(a))
                if exact:
                    maximum = max(maximum or 0.0, 0.0)
                else:
                    delta = b.to(dtype) - a
                    norm_delta = math.hypot(norm_delta, norm(delta))
                    maximum = max(maximum or 0.0, delta.abs().max().item())
            elif exact:
                maximum = max(maximum or 0.0, 0.0)
            return
        if isinstance(a, dict):
            for key in a:
                child_path = f"{path}.{key}" if path else str(key)
                if key in b:
                    visit(a[key], b[key], child_path)
                else:
                    mismatch(child_path, "missing from candidate")
                    metrics_valid = False
            for key in b:
                if key not in a:
                    child_path = f"{path}.{key}" if path else str(key)
                    mismatch(child_path, "unexpected in candidate")
                    metrics_valid = False
            return
        if isinstance(a, (list, tuple)):
            if len(a) != len(b):
                mismatch(path, f"sequence length: {len(a)} != {len(b)}")
                metrics_valid = False
            for index, (item_a, item_b) in enumerate(zip(a, b)):
                visit(item_a, item_b, f"{path}[{index}]")
            return
        if type(a) is float:
            if not math.isfinite(a) or not math.isfinite(b):
                mismatch(path, "nonfinite scalar value")
                finite = False
            elif struct.pack("d", a) != struct.pack("d", b):
                mismatch(path, "scalar bits differ")
        elif a != b:
            mismatch(path, "scalar values differ")

    visit(left, right, path)
    relative_l2 = absolute_error = None
    if metrics_valid and finite and maximum is not None and math.isfinite(maximum):
        absolute_error = maximum
        if math.isfinite(norm_delta) and math.isfinite(norm_reference):
            relative_l2 = norm_delta / norm_reference if norm_reference else (0.0 if norm_delta == 0 else None)
    return {"bitwise_equal": not mismatches, "finite": finite, "mismatches": mismatches,
            "max_abs_error": absolute_error, "relative_l2_error": relative_l2,
            "tensor_count": tensor_count}


def compare_values(left, right, path=""):
    """Return exact mismatch paths and the largest floating tensor error."""
    result = compare_state(left, right, path)
    paths = [item["path"] for item in result["mismatches"]]
    if not path and isinstance(left, dict):
        paths = [f".{item}" if item != "<root>" else item for item in paths]
    return paths, result["max_abs_error"], result["tensor_count"]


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
            options.append("--fp32-matmul-mode=strict")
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
