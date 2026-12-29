"""Compare continuous and genuinely interrupted 43M BASE training on admitted LCCC."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile

import torch

from nanochat.checkpoint_manager import find_last_step, load_checkpoint_with_tokenizer
from nanochat.dataset_isolation import checked_sha256, split_inventory
from nanochat.run_identity import source_fingerprint
from scripts.accept_lccc_resume import compare_state
from scripts.ampere_verify import tensor_digest
from scripts.cloud_torch24_compat import probe_runtime


TAG = "lccc-43m-resume"
PROTOCOL = 3
EXPECTED_VOCAB = 16_384
EXPECTED_PARAMETERS = 43_253_760
WALL_TIME = frozenset({"cumulative_update_seconds", "total_training_time"})
PREFLIGHT_REPORT_LOCATION = frozenset({"timestamp", "file"})
UPDATE_KEYS = ("step", "nominal_tokens", "valid_targets", "loss_nats_sum", "loss_per_target",
               "lr_multiplier", "learning_rates")
MODEL_SHAPE = {
    "n_layer": 8, "n_head": 8, "n_kv_head": 8, "n_embd": 512, "ffn_hidden_dim": 1472,
    "sequence_len": 1024, "vocab_size": EXPECTED_VOCAB, "text_profile": "plain",
}
REPO = Path(__file__).resolve().parents[1]


def _write_json(path, value):
    fd, filename = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _runtime(compat, device):
    result = probe_runtime(compat)
    result["device"] = device
    if device == "cuda":
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("GPU replay requires a single visible CUDA device with BF16 support")
        properties = torch.cuda.get_device_properties(0)
        result["gpu"] = {"name": properties.name, "capability": list(torch.cuda.get_device_capability(0)),
                         "memory_bytes": properties.total_memory}
    return result


def _now():
    return datetime.now(timezone.utc).isoformat()


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_identity(directory, step, metadata):
    return {"step": step, "checkpoint_id": metadata["checkpoint_id"],
            "metadata_sha256": _file_hash(directory / f"meta_{step:06d}.json"),
            "manifest": metadata["checkpoint_manifest"]}


def _append_trace(stream, event, **fields):
    stream.write(json.dumps({"event": event, **fields}, allow_nan=False) + "\n")
    stream.flush()


def _worker():
    """Observe real model inputs and stop only after the checkpoint's labels commit."""
    from nanochat import checkpoint_manager
    from nanochat.exposure_audit import ExposureAudit
    from nanochat.gpt import GPT
    from nanochat.run_identity import RunRecorder

    runtime = _runtime(os.environ["NANOCHAT_ACCEPT_COMPAT_MODE"], os.environ["NANOCHAT_ACCEPT_DEVICE"])
    init, forward, log, publish, record = (GPT.init_weights, GPT.forward, RunRecorder.log,
        checkpoint_manager.publish_checkpoint_labels, ExposureAudit.record_step)
    inputs = []
    references = []
    optimizer_updates = []
    setup_optimizer = GPT.setup_optimizer
    stream = Path(os.environ["NANOCHAT_ACCEPT_TRACE"]).open("x", encoding="utf-8")
    with stream:
        _append_trace(stream, "runtime", **runtime, pid=os.getpid())

        def track_optimizer(model, *args, **kwargs):
            optimizer = setup_optimizer(model, *args, **kwargs)

            def record_update(actual, _args, _kwargs):
                groups = [{key: group[key] for key in ("kind", "lr", "momentum", "betas", "weight_decay")
                           if key in group} for group in actual.param_groups]
                optimizer_updates.append({"statistics": actual.last_step_stats, "groups": groups})

            optimizer.register_step_post_hook(record_update)
            return optimizer

        def observe_init(model, *args, **kwargs):
            result = init(model, *args, **kwargs)
            state = model.state_dict()
            if state and not any(value.is_meta for value in state.values()):
                _append_trace(stream, "initialization", parameter_count=sum(p.numel() for p in model.parameters()),
                              state_sha256=tensor_digest(state.values()))
            return result

        def observe_forward(model, tokens, targets=None, *args, **kwargs):
            if model.training and torch.is_grad_enabled() and targets is not None:
                documents = kwargs.get("document_ids")
                if documents is None:
                    raise RuntimeError("43M acceptance requires actual packed document IDs")
                inputs.append({
                    "input_sha256": tensor_digest((tokens,)), "target_sha256": tensor_digest((targets,)),
                    "document_id_sha256": tensor_digest((documents,)),
                    "target_mask_sha256": tensor_digest((targets.ne(-1),)),
                })
            return forward(model, tokens, targets, *args, **kwargs)

        def observe_exposure(audit, step, packed_refs, **kwargs):
            references.append(hashlib.sha256(json.dumps(packed_refs, sort_keys=True).encode()).hexdigest())
            return record(audit, step, packed_refs, **kwargs)

        def observe_update(recorder, event, *, step=None, **fields):
            result = log(recorder, event, step=step, **fields)
            if event == "started":
                manifest = recorder.directory / "manifest.json"
                recorded = json.loads(manifest.read_text(encoding="utf-8"))
                if recorded["source_fingerprint"] != os.environ["NANOCHAT_ACCEPT_SOURCE"]:
                    raise RuntimeError("Training process source differs from the frozen 43M plan")
                _append_trace(stream, "source", source_fingerprint=recorded["source_fingerprint"],
                              manifest_path=str(manifest), manifest_sha256=_file_hash(manifest))
            if event == "update":
                if len(inputs) != 1 or len(references) != 1 or len(optimizer_updates) != 1:
                    raise RuntimeError("43M acceptance missed an update's inputs or packed document references")
                _append_trace(stream, "update", **{key: step if key == "step" else fields[key] for key in UPDATE_KEYS},
                              batch=inputs[0], packed_references_sha256=references[0],
                              optimizer=optimizer_updates[0])
                inputs.clear()
                references.clear()
                optimizer_updates.clear()
            return result

        def interrupt(directory, step, *args, **kwargs):
            result = publish(directory, step, *args, **kwargs)
            if step == int(os.environ["NANOCHAT_ACCEPT_INTERRUPT_STEP"]):
                os.fsync(stream.fileno())
                os._exit(75)
            return result

        GPT.init_weights, GPT.forward, RunRecorder.log = observe_init, observe_forward, observe_update
        GPT.setup_optimizer = track_optimizer
        ExposureAudit.record_step = observe_exposure
        checkpoint_manager.publish_checkpoint_labels = interrupt
        sys.argv = ["scripts.base_train", *sys.argv[1:]]
        runpy.run_module("scripts.base_train", run_name="__main__")


def _read_trace(path, expected_steps):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    updates = [row for row in rows if row["event"] == "update"]
    if [row["step"] for row in updates] != list(expected_steps):
        raise ValueError(f"Missing, repeated or unordered optimizer updates in {path}")
    init = [row for row in rows if row["event"] == "initialization"]
    if not rows or rows[0]["event"] != "runtime":
        raise ValueError(f"Interpreter verification is missing in {path}")
    for row in updates:
        batch = row.get("batch")
        opt = row.get("optimizer") or {}
        stats = opt.get("statistics") or {}
        groups = opt.get("groups") or []
        packed = row.get("packed_references_sha256")
        if (not set(UPDATE_KEYS) <= row.keys() or row["nominal_tokens"] != 4096
                or type(row["valid_targets"]) is not int or not 0 < row["valid_targets"] <= 4096
                or not isinstance(batch, dict)
                or set(batch) != {"input_sha256", "target_sha256", "document_id_sha256", "target_mask_sha256"}
                or not all(map(_is_hash, [*batch.values(), packed]))
                or not isinstance(row["learning_rates"], list) or not row["learning_rates"]
                or not isinstance(groups, list) or not all(isinstance(group, dict) for group in groups)
                or [group.get("lr") for group in groups] != row["learning_rates"]
                or set(group.get("kind") for group in groups) != {"adamw", "muon"}
                or type(stats.get("clipped")) is not bool
                or not all(type(value) in (int, float) and math.isfinite(value)
                           for value in [row["lr_multiplier"], row["loss_nats_sum"], row["loss_per_target"],
                                         stats.get("global_grad_norm"), stats.get("clip_coefficient"),
                                         *row["learning_rates"]])):
            raise ValueError(f"Malformed committed update at step {row['step']} in {path}")
    return rows[0], init, updates


def _is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _verify_dataset(data_dir, identity):
    inventory = split_inventory(data_dir)
    actual = {(split, source, path) for split, roots in inventory.items() for source, path in roots}
    recorded = {(row["split"], row["source"], row["path"]) for row in identity["shards"]}
    if actual != recorded:
        raise ValueError("Dataset split inventory differs from the recorded trajectory")
    for row in (*identity["shards"], *identity["manifests"]):
        path = Path(row["path"])
        digest = checked_sha256(path)[0] if path.is_file() else None
        if digest != row["sha256"]:
            raise ValueError(f"Dataset file differs from the recorded trajectory: {path}")


def _replay_training_policy(policy):
    """Compare every preflight decision while ignoring its publication location."""
    if not isinstance(policy.get("attention_preflight"), dict):
        return policy
    return {**policy, "attention_preflight": {key: value for key, value in policy["attention_preflight"].items()
                                              if key not in PREFLIGHT_REPORT_LOCATION}}


def _dataset_binding(data_dir):
    inventory = split_inventory(data_dir)
    return {
        "shards": [{"split": split, "source": source, "path": path, "sha256": checked_sha256(Path(path))[0]}
                   for split, entries in inventory.items() for source, path in entries],
        "manifests": [{"path": str(path), "sha256": checked_sha256(path)[0] if path.is_file() else None}
                      for source in dict.fromkeys(source for source, _ in inventory["train"])
                      for path in (Path(source) / "manifest.json",)],
    }


def _training_arguments(args, dtype):
    return [
        "--dataset-path", str(args.dataset_path), f"--device-type={args.device}", "--training-mode=single",
        f"--compute-dtype={dtype}", "--fp32-matmul-mode=strict", "--attention-backend=sdpa", "--depth=8",
        "--aspect-ratio=64", "--head-dim=64", "--attention=mha", "--text-profile=plain",
        "--max-seq-len=1024", "--ffn-align=64", "--ffn-hidden-dim=1472", "--device-batch-size=4",
        "--total-batch-size=4096", f"--num-iterations={args.steps}",
        "--independent-documents", "--packing-policy=obfd", "--track-packed-refs",
        "--reject-cross-split-duplicates", f"--model-tag={TAG}",
        "--model-seed=42", "--data-shuffle-seed=42", "--warmup-steps=40",
        "--warmdown-ratio=.65", "--final-lr-frac=.05", "--eval-every=100",
        "--eval-tokens=16384", "--core-metric-every=-1", "--sample-every=-1",
        f"--save-every={args.interrupt_step}", "--save-every-seconds=0", "--cuda-graph=off",
        "--compile-projection=off", "--compile-rmsnorm=off", "--tune-gemm=off",
        "--grouped-gemm=off", "--moe-fusion=off", "--fused-ce=off",
        "--prefetch" if args.device == "cuda" else "--no-prefetch",
    ]


def _runs(args, roots, common, runtime, *, continuous_only=False):
    tracker = args.work / "run_execution.json"
    plan = {"protocol": PROTOCOL, "steps": args.steps, "interrupt_step": args.interrupt_step,
            "command_arguments": common, "dataset_path": str(args.dataset_path),
            "dataset_binding": _dataset_binding(args.dataset_path),
            "cache_plan": "Each fresh arm starts with its own cold cache. Restore reuses only the interrupted arm's cache.",
            "tokenizer_snapshot_sha256": _file_hash(args.tokenizer_dir / "tokenizer.json"),
            "runtime": runtime, "source_fingerprint": source_fingerprint(REPO)["sha256"],
            "dependency_lock_sha256": _file_hash(REPO / "uv.lock")}
    if args.compare_only:
        recorded = json.loads(tracker.read_text(encoding="utf-8"))
        if recorded["plan"] != plan:
            raise ValueError("Prior 43M execution does not match the current plan or runtime")
        return recorded["runs"], plan

    args.work.mkdir(parents=True)
    for root in roots.values():
        root.mkdir()
        shutil.copytree(args.tokenizer_dir, root / "tokenizer")
    execution = {"plan": plan, "runs": {}}
    _write_json(tracker, execution)
    _write_json(args.work / "resume43m_config.json", plan)
    arms = (
        ("full", "full", False, (), 0),
        ("crash", "resumed", True, (), 75),
        ("resume", "resumed", False, (f"--resume-from-step={args.interrupt_step}",), 0),
    )
    for name, root_name, crash, extra, expected in (arms[:1] if continuous_only else arms):
        root = roots[root_name]
        command = [sys.executable, "-c", "from scripts.accept_lccc_resume_43m import _worker; _worker()",
                   *common, "--exposure-audit-dir", str(root / "exposure"),
                   "--tokenized-cache-dir", str(root / "token_cache"), *extra]
        env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), NANOCHAT_TOKENIZER_DIR=str(root / "tokenizer"),
                   NANOCHAT_OFFLINE="1", WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NANOCHAT_STRICT_REPLAY="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   NANOCHAT_ACCEPT_COMPAT_MODE=args.compat,
                   NANOCHAT_ACCEPT_DEVICE=args.device,
                   NANOCHAT_ACCEPT_SOURCE=plan["source_fingerprint"],
                   NANOCHAT_ACCEPT_INTERRUPT_STEP=str(args.interrupt_step if crash else -1),
                   NANOCHAT_ACCEPT_TRACE=str(args.work / f"{name}.trace.jsonl"))
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
            env.pop(key, None)
        log = args.work / f"{name}.log"
        outcome = execution["runs"][name] = {"command": command, "log": str(log), "exit_code": None,
                                              "expected_exit_code": expected, "started_at": _now()}
        _write_json(tracker, execution)
        with log.open("x", encoding="utf-8") as stream, subprocess.Popen(
            command, env=env, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT,
        ) as child:
            outcome["pid"] = child.pid
            _write_json(tracker, execution)
            try:
                outcome["exit_code"] = child.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                child.kill()
                outcome.update(timed_out=True, exit_code=child.wait(), finished_at=_now())
                _write_json(tracker, execution)
                raise
        outcome["finished_at"] = _now()
        outcome["log_sha256"] = _file_hash(log)
        trace = args.work / f"{name}.trace.jsonl"
        if trace.is_file():
            outcome["trace_sha256"] = _file_hash(trace)
        _write_json(tracker, execution)
        if outcome["exit_code"] != expected:
            raise RuntimeError(f"{name} exited {outcome['exit_code']}, expected {expected}. See {log}")
        if name == "crash":
            directory = root / "base_checkpoints" / TAG
            if find_last_step(directory, purpose="resume") != args.interrupt_step:
                raise RuntimeError("Interrupted run did not publish the expected recoverable checkpoint")
            metadata_path = directory / f"meta_{args.interrupt_step:06d}.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            outcome["checkpoint"] = _checkpoint_identity(directory, args.interrupt_step, metadata)
            _write_json(tracker, execution)
    return execution["runs"], plan


def _compare(args, roots, outcomes, plan, *, report_dir=None):
    runtime = plan["runtime"]
    if {name: record["exit_code"] for name, record in outcomes.items()} != {"full": 0, "crash": 75, "resume": 0}:
        raise ValueError("43M comparison needs original process exits 0, 75 and 0")
    pids = [record.get("pid") for record in outcomes.values()]
    if any(type(pid) is not int or pid < 1 for pid in pids) or len(set(pids)) != 3:
        raise ValueError("43M comparison requires three distinct training processes")
    directories = [root / "base_checkpoints" / TAG for root in roots.values()]

    def state(directory, step):
        return load_checkpoint_with_tokenizer(directory, step, torch.device("cpu"), load_optimizer=True)

    def compare_checkpoints(loaded):
        model, optimizer, metadata, _ = zip(*loaded)
        if any(sum(tensor.numel() for tensor in item.values()) != EXPECTED_PARAMETERS for item in model):
            raise ValueError("Checkpoint is outside the frozen 43,253,760-parameter model contract")
        if any(not data or not data["state"] for data in optimizer):
            raise ValueError("Missing optimizer tensors")
        for row in metadata:
            cursor = row["dataloader"]["states"][0]
            if cursor["version"] != 3 or cursor["config"]["packing_algorithm"] != "obfd_window_v1":
                raise ValueError("43M comparison needs OBFD loader v3 on both sides")
            precision = row["precision_policy"]
            dtype = args.compute_dtype or ("bfloat16" if args.device == "cuda" else "float32")
            if (any(row["model_config"].get(key) != value for key, value in MODEL_SHAPE.items())
                    or precision["compute_dtype"] != dtype or precision["tf32_enabled"]
                    or precision["fp32_matmul_mode"] != "strict"
                    or row["tokenizer"]["sha256"] != plan["tokenizer_snapshot_sha256"]):
                raise ValueError("Checkpoint model, precision or tokenizer differs from the frozen plan")
            schedule = row["training_schedule"]
            expected = {"num_iterations": args.steps, "total_batch_size": 4096, "grad_accum_steps": 1,
                        "warmup_steps": 40, "warmdown_ratio": .65, "final_lr_frac": .05,
                        "strict_replay": True, "model_seed": 42, "data_shuffle_seed": 42}
            if any(schedule.get(key) != value for key, value in expected.items()):
                raise ValueError("Checkpoint schedule differs from the frozen plan")
            identity = row["training_data_identity"]
            for key in ("manifests", "shards"):
                by_path = lambda record: record["path"]
                if sorted(identity[key], key=by_path) != sorted(plan["dataset_binding"][key], key=by_path):
                    raise ValueError("Checkpoint data differs from the frozen plan")
            policy = row["training_policy"]
            if policy["attention_backend"] != "sdpa" or policy["independent_documents"] is not True:
                raise ValueError("Checkpoint did not use document-isolated SDPA")
        items = {"model": model, "optimizer": optimizer}
        for key in ("dataloader", "precision_policy", "training_schedule", "validation_details",
                    "training_data_identity", "model_config", "tokenizer"):
            items[key] = tuple(row[key] for row in metadata)
        items["training_policy"] = tuple(_replay_training_policy(row["training_policy"]) for row in metadata)
        items["loop_state"] = tuple({key: value for key, value in row["loop_state"].items() if key not in WALL_TIME}
                                     for row in metadata)
        return {key: compare_state(*pair) for key, pair in items.items()}

    boundary_loaded = [state(directory, args.interrupt_step) for directory in directories]
    crash_metadata = boundary_loaded[1][2]
    boundary_identity = _checkpoint_identity(directories[1], args.interrupt_step, crash_metadata)
    if outcomes["crash"].get("checkpoint") != boundary_identity:
        raise ValueError("Interrupted checkpoint identity differs from the recorded process boundary")
    boundary = compare_checkpoints(boundary_loaded)
    boundary_ids = [_checkpoint_identity(directory, args.interrupt_step, row[2])
                    for directory, row in zip(directories, boundary_loaded)]
    del boundary_loaded
    final = [state(directory, args.steps) for directory in directories]
    if any(row[3].get_vocab_size() != EXPECTED_VOCAB or not row[2]["optimization_run"]["terminal_work_complete"]
           for row in final):
        raise ValueError("Final checkpoints must have the accepted tokenizer size and completed terminal work")
    comparisons = compare_checkpoints(final)
    if args.compare_only:
        _verify_dataset(args.dataset_path, final[0][2]["training_data_identity"])
    initializations, updates = {}, {}
    for name, span in (("full", range(1, args.steps + 1)), ("crash", range(1, args.interrupt_step + 1)),
                       ("resume", range(args.interrupt_step + 1, args.steps + 1))):
        trace = args.work / f"{name}.trace.jsonl"
        if (outcomes[name].get("trace_sha256") != _file_hash(trace)
                or outcomes[name].get("log_sha256") != _file_hash(args.work / f"{name}.log")):
            raise ValueError(f"{name} process evidence differs from the original execution")
        observed_runtime, initializations[name], updates[name] = _read_trace(trace, span)
        if (observed_runtime.get("pid") != outcomes[name]["pid"]
                or any(observed_runtime.get(key) != value for key, value in runtime.items())):
            raise ValueError(f"{name} imported a different runtime")
        (source,) = (row for row in map(json.loads, trace.read_text(encoding="utf-8").splitlines())
                     if row["event"] == "source")
        if (source["source_fingerprint"] != plan["source_fingerprint"]
                or source["manifest_sha256"] != _file_hash(Path(source["manifest_path"]))):
            raise ValueError(f"{name} process source evidence differs")
    comparisons["initializations"] = compare_state(initializations["full"], initializations["crash"])
    if len(initializations["full"]) != 1 or initializations["full"][0]["parameter_count"] != EXPECTED_PARAMETERS \
            or initializations["resume"]:
        raise ValueError("Expected one real initialization per fresh process and none during resume")
    comparisons["observed_updates"] = compare_state(updates["full"], updates["crash"] + updates["resume"])
    if updates["full"][-1]["lr_multiplier"] != .05:
        raise ValueError("The last actual update did not use a 0.05 LR multiplier")
    first_after_resume = updates["resume"][:3]
    identical = all(row["bitwise_equal"] for row in (*comparisons.values(), *boundary.values()))
    final_ids = [_checkpoint_identity(directory, args.steps, row[2])
                 for directory, row in zip(directories, final)]
    if report_dir is None and not args.compare_only:
        report_dir = args.work
    if report_dir is not None:
        for name, filename in (("full", f"continuous_{args.steps}_metrics.jsonl"),
                               ("crash", f"interrupted_{args.interrupt_step}_metrics.jsonl"),
                               ("resume", f"resumed_{args.steps - args.interrupt_step}_metrics.jsonl")):
            (report_dir / filename).write_text(
                "".join(json.dumps(row, allow_nan=False) + "\n" for row in updates[name]), encoding="utf-8")
        _write_json(report_dir / "next_batch_comparison.json", {
            "checkpoint_step": args.interrupt_step,
            "cursor_contract": "Checkpoint represents the prefetched next unconsumed batch.",
            "saved_loader_state": boundary["dataloader"],
            "subsequent_batches": [{"step": right["step"], "continuous": left["batch"], "resumed": right["batch"],
                                    "document_references_equal": left["packed_references_sha256"] == right["packed_references_sha256"],
                                    "batch_equal": left["batch"] == right["batch"]}
                                   for left, right in zip(updates["full"][args.interrupt_step:], first_after_resume)],
        })
        _write_json(report_dir / "checkpoint_manifest.json", {"boundary": boundary_ids, "final": final_ids})
        _write_json(report_dir / "determinism_comparison.json", {
            "bitwise_equal": identical, "criterion": "bitwise", "boundary": boundary, "final": comparisons,
            "natural_variance_control_required": not identical, "wall_time_fields": sorted(WALL_TIME),
            "attention_preflight_publication_fields": sorted(PREFLIGHT_REPORT_LOCATION),
        })
    return {
        "comparison_protocol": PROTOCOL, "model_tag": TAG, "dataset_path": str(args.dataset_path),
        "planned_updates": args.steps, "interruption_step": args.interrupt_step, "runs": outcomes,
        "runtime": runtime, "source_fingerprint": plan["source_fingerprint"],
        "dependency_lock_sha256": plan["dependency_lock_sha256"],
        "bitwise_equal": identical, "within_tolerance": identical,
        "floating_point_acceptance": "bitwise", "model_state_elements": EXPECTED_PARAMETERS,
        "model_tensor_count": comparisons["model"]["tensor_count"],
        "optimizer_tensor_count": comparisons["optimizer"]["tensor_count"],
        "model_max_abs_error": comparisons["model"]["max_abs_error"],
        "optimizer_max_abs_error": comparisons["optimizer"]["max_abs_error"],
        "model_relative_l2_error": comparisons["model"]["relative_l2_error"],
        "optimizer_relative_l2_error": comparisons["optimizer"]["relative_l2_error"],
        "tokenizer_same": comparisons["tokenizer"]["bitwise_equal"],
        "checkpoint_identities": final_ids,
        "initializations": initializations, "first_updates_after_resume": first_after_resume,
        "boundary_comparison": boundary, "comparison": comparisons,
        "excluded_wall_time_fields": sorted(WALL_TIME),
        "excluded_attention_preflight_publication_fields": sorted(PREFLIGHT_REPORT_LOCATION),
    }


def _natural_variance_control(args, original, common, runtime):
    control = argparse.Namespace(**vars(args))
    control.work = args.work / "natural-variance-control"
    repeated = control.work / "full"
    outcomes, _ = _runs(control, {"full": repeated}, common, runtime, continuous_only=True)
    _, _, first_updates = _read_trace(args.work / "full.trace.jsonl", range(1, args.steps + 1))
    _, _, second_updates = _read_trace(control.work / "full.trace.jsonl", range(1, args.steps + 1))
    left, right = (load_checkpoint_with_tokenizer(root / "base_checkpoints" / TAG, args.steps,
                                                 torch.device("cpu"), load_optimizer=True)
                   for root in (original, repeated))
    return {"execution": outcomes["full"], "model": compare_state(left[0], right[0]),
            "optimizer": compare_state(left[1], right[1]), "observed_updates": compare_state(first_updates, second_updates),
            "dataloader": compare_state(left[2]["dataloader"], right[2]["dataloader"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--interrupt-step", type=int, default=50)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--compute-dtype", choices=("bfloat16", "float32"))
    parser.add_argument("--compat", choices=("auto", "required", "off"), default="auto")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.interrupt_step < args.steps or args.timeout < 1:
        parser.error("Require 0 < interrupt-step < steps and a positive timeout")
    for name in ("dataset_path", "tokenizer_dir", "work"):
        setattr(args, name, getattr(args, name).resolve())
    if args.work.exists() != args.compare_only:
        parser.error("Work directory must be new, or existing with --compare-only")
    if not args.dataset_path.is_dir() or not (args.tokenizer_dir / "tokenizer.json").is_file():
        parser.error("Dataset directory and a real tokenizer snapshot are required")
    from nanochat.tokenizer import RustBPETokenizer

    if RustBPETokenizer.from_directory(args.tokenizer_dir).get_vocab_size() != EXPECTED_VOCAB:
        parser.error(f"43M acceptance requires actual vocabulary size {EXPECTED_VOCAB}")
    runtime = _runtime(args.compat, args.device)
    dtype = args.compute_dtype or ("bfloat16" if args.device == "cuda" else "float32")
    roots = {name: args.work / name for name in ("full", "resumed")}
    common = _training_arguments(args, dtype)
    outcomes, plan = _runs(args, roots, common, runtime)
    result = _compare(args, roots, outcomes, plan)
    output = args.work / ("comparison_rechecked.json" if args.compare_only else "comparison.json")
    _write_json(output, result)
    if not args.compare_only:
        _write_json(args.work / "checkpoint_comparison.json", result)
        if not result["bitwise_equal"]:
            diagnostic = args.work / "determinism_comparison.json"
            details = json.loads(diagnostic.read_text(encoding="utf-8"))
            details["natural_variance_control"] = _natural_variance_control(args, roots["full"], common, runtime)
            _write_json(diagnostic, details)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    if not result["bitwise_equal"]:
        raise RuntimeError(f"Continuous and resumed 43M states differ. See {output}")


if __name__ == "__main__":
    main()
