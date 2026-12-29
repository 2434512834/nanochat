"""Exercise long-document updates through the production Base OBFD pipeline."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import pyarrow.parquet as pq
import torch

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer
from nanochat.dataset import get_parquet_paths
from nanochat.run_identity import source_fingerprint
from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
from scripts.accept_lccc_resume import compare_state


LENGTHS = (8192, 32768, 131072, 524288, 1048576)
ROOT = Path(__file__).resolve().parents[1]
TAG = "long-context"
INTERRUPTED = 75


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def _write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _dataset_paths(data, parquet=None):
    data = data.resolve() if data else parquet.resolve().parent.parent
    splits = {}
    for split in ("train", "val"):
        paths = get_parquet_paths(split, data)
        if len(paths) != 1:
            raise ValueError(f"Long-document {split} requires exactly one shard")
        shard = Path(paths[0]).resolve(strict=True)
        if pq.ParquetFile(shard).metadata.num_rows != 1:
            raise ValueError(f"Long-document {split} requires exactly one source row")
        digest = _sha256(shard)
        item = {"path": str(shard), "sha256": digest}
        manifest = data / ("source-100.json" if split == "train" else "source-10.json")
        if manifest.is_file():
            source = json.loads(manifest.read_bytes())
            expected_id = "100" if split == "train" else "10"
            if source.get("document_id") != expected_id or source.get("parquet_sha256") != digest:
                raise ValueError(f"Gutenberg provenance does not match {shard}")
            item.update(document_id=expected_id, provenance_sha256=_sha256(manifest))
        splits[split] = item
    if parquet is not None and parquet.resolve() != Path(splits["train"]["path"]):
        raise ValueError("--parquet must identify the Train shard under the chosen dataset")
    if splits["train"]["sha256"] == splits["val"]["sha256"]:
        raise ValueError("Train and validation require distinct source documents")
    combined = data / "source_identity.json"
    if combined.is_file():
        provenance = json.loads(combined.read_bytes())
        for split, document_id in (("train", "100"), ("val", "10")):
            source = provenance[document_id]
            item = splits[split]
            if source["split"] != split or source["shard_sha256"] != item["sha256"]:
                raise ValueError(f"Gutenberg provenance does not match {item['path']}")
            item.update(document_id=document_id, text_sha256=source["text_sha256"],
                        provenance_sha256=_sha256(combined))
    return data, splits


def _invoke(command, directory, env, name, expected=0):
    log = directory / f"{name}.log"
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, *command], cwd=ROOT, env=env, text=True,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode != expected:
        raise RuntimeError(f"{name} exited {result.returncode}, expected {expected}. See {log}")
    return {"exit_code": result.returncode, "expected_exit_code": expected, "log": str(log)}


def _train_worker(run_directory, stop_step, options):
    """Observe work the production loop actually executes."""
    from nanochat import checkpoint_manager
    from nanochat.exposure_audit import ExposureAudit
    from nanochat.gpt import GPT
    from nanochat.optim import MuonAdamW
    from nanochat.run_identity import RunRecorder

    run_directory = Path(run_directory)
    forward, backward, apply_update = GPT.forward, torch.Tensor.backward, MuonAdamW.step
    record_exposure, log = ExposureAudit.record_step, RunRecorder.log
    stats = {}
    cuda = "--device-type=cuda" in options

    def capture_forward(model, inputs, targets=None, *args, **kwargs):
        training = model.training and torch.is_grad_enabled() and targets is not None
        if not training:
            return forward(model, inputs, targets, *args, **kwargs)
        if "input_sha256" in stats or kwargs.get("document_ids") is None:
            raise ValueError("Expected one isolated production batch per update")
        for key, tensor in (("input_sha256", inputs), ("target_sha256", targets),
                            ("document_ids_sha256", kwargs["document_ids"])):
            stats[key] = hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        stats["batch_shape"] = list(inputs.shape)
        if cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        loss = forward(model, inputs, targets, *args, **kwargs)
        if cuda:
            torch.cuda.synchronize()
        stats["forward_seconds"] = time.perf_counter() - started
        stats["recurrent_layers"] = []
        for block in model.transformer.h:
            layer = block.attn
            backend = layer.last_gdn_backend
            stride = layer.parallel_stride if backend == "chunk_delta" else layer.serial_stride
            stats["recurrent_layers"].append({"backend": backend, "stride": stride})
        return loss

    def capture_backward(loss, *args, **kwargs):
        if "forward_seconds" not in stats or "backward_seconds" in stats:
            return backward(loss, *args, **kwargs)
        if cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = backward(loss, *args, **kwargs)
        if cuda:
            torch.cuda.synchronize()
        stats["backward_seconds"] = time.perf_counter() - started
        return result

    def capture_update(optimizer, *args, **kwargs):
        params = [value for group in optimizer.param_groups for value in group["params"]]
        before = [value.detach().clone() for value in params]
        if cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = apply_update(optimizer, *args, **kwargs)
        if cuda:
            torch.cuda.synchronize()
        stats["optimizer_seconds"] = time.perf_counter() - started
        stats["parameter_update_l2"] = math.sqrt(sum(
            float((value.detach().double() - old.double()).square().sum())
            for value, old in zip(params, before, strict=True)
        ))
        stats["optimizer_stats"] = optimizer.last_step_stats
        return result

    def capture_exposure(audit, step, packed_refs, **kwargs):
        result = record_exposure(audit, step, packed_refs, **kwargs)
        if len(packed_refs) != 1:
            raise ValueError("Long context requires one physical row per optimizer update")
        stats["source_intervals"] = packed_refs[0]
        return result

    def capture_event(recorder, event, *, step=None, **fields):
        result = log(recorder, event, step=step, **fields)
        if event == "update":
            row = {**fields, **stats, "step": step}
            row["input_tokens_per_second"] = row["nominal_tokens"] / row["step_seconds"]
            row["effective_tokens_per_second"] = row["valid_targets"] / row["step_seconds"]
            if cuda:
                row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved())
            with (run_directory / f"update-{step:06d}.json").open("x", encoding="utf-8") as stream:
                json.dump(row, stream, ensure_ascii=False, allow_nan=False)
            stats.clear()
        return result

    if stop_step:
        publish = checkpoint_manager.publish_checkpoint_labels

        def stop_after_commit(directory, step, *args, **kwargs):
            status = publish(directory, step, *args, **kwargs)
            if step == stop_step:
                os._exit(INTERRUPTED)
            return status

        checkpoint_manager.publish_checkpoint_labels = stop_after_commit
    GPT.forward, torch.Tensor.backward, MuonAdamW.step = capture_forward, capture_backward, capture_update
    ExposureAudit.record_step, RunRecorder.log = capture_exposure, capture_event
    sys.argv = ["scripts.base_train", *options]
    runpy.run_module("scripts.base_train", run_name="__main__")


def _checkpoint(root, step):
    return load_checkpoint_with_tokenizer(root / "base_checkpoints" / TAG, step,
                                          torch.device("cpu"), load_optimizer=True, mmap=True)


def _updates(root, length, steps):
    rows = [json.loads(path.read_bytes()) for path in sorted(root.glob("update-*.json"))]
    if [row["step"] for row in rows] != list(range(1, steps + 1)):
        raise ValueError(f"{root} needs exactly {steps} contiguous successful updates")
    for row in rows:
        if (row["batch_shape"] != [1, length] or row["nominal_tokens"] != length
                or not row["valid_targets"] or not math.isfinite(row["loss_per_target"])
                or not math.isfinite(row["optimizer_stats"]["global_grad_norm"])
                or not row["parameter_update_l2"] > 0 or row.get("backward_seconds") is None):
            raise ValueError(f"Invalid long-context update evidence at step {row['step']}")
    return rows


def _coverage(rows):
    """Count successful supervision by physical source offsets, independent of epoch."""
    by_document = {}
    total = 0
    longest = 0
    for row in rows:
        row_targets = 0
        row_longest = 0
        for fragment in row["source_intervals"]:
            epoch, shard, group, source_row = fragment["ref"]
            key = (shard, group, source_row)
            start = fragment["document_offset"] + fragment.get("overlap_tokens", 0)
            count = fragment["supervised_tokens"]
            end = start + count
            if not 1 <= start <= end <= fragment["original_tokens"]:
                raise ValueError("Source interval exceeds the original document")
            document = by_document.setdefault(key, {"source_tokens": fragment["original_tokens"] - 1,
                                                     "epochs": set(), "ranges": []})
            if document["source_tokens"] != fragment["original_tokens"] - 1:
                raise ValueError("Source document token count changed")
            document["epochs"].add(epoch)
            document["ranges"].append((start, end))
            row_targets += count
            row_longest = max(row_longest, count)
        if row_targets != row["valid_targets"]:
            raise ValueError("Source ranges do not match effective supervision")
        row["longest_contiguous_supervised_tokens"] = row_longest
        longest = max(longest, row_longest)
        total += row_targets
    unique = 0
    for doc in by_document.values():
        end = 0
        for start, stop in sorted(doc["ranges"]):
            unique += max(0, stop - max(start, end))
            end = max(end, stop)
    corpus = sum(doc["source_tokens"] for doc in by_document.values())
    return {"valid_targets": total, "unique_source_target_offsets": unique,
            "repeated_source_target_offsets": total - unique, "source_body_tokens": corpus,
            "source_coverage": unique / corpus, "longest_contiguous_supervised_tokens": longest,
            "epochs": sorted({epoch for doc in by_document.values() for epoch in doc["epochs"]})}


def _compare(left, right, left_rows, right_rows):
    model_l, optim_l, meta_l, _ = left
    model_r, optim_r, meta_r, _ = right
    comparisons = {"weights": (model_l, model_r), "optimizer": (optim_l, optim_r)}
    for field in ("dataloader", "training_schedule", "validation_details", "model_config_sha256", "tokenizer"):
        comparisons[field] = (meta_l[field], meta_r[field])
    # Wall-time observations have no effect on training replay.
    keys = ("torch_rng_states", "cumulative_data_metrics", "smooth_train_loss")
    comparisons["loop_state"] = tuple({key: meta["loop_state"][key] for key in keys}
                                      for meta in (meta_l, meta_r))
    row_keys = ("input_sha256", "target_sha256", "document_ids_sha256", "source_intervals",
                "loss_nats_sum", "valid_targets", "learning_rates", "parameter_update_l2")
    comparisons["updates"] = tuple([{key: row[key] for key in row_keys} for row in rows]
                                   for rows in (left_rows, right_rows))
    result = {name: compare_state(*values) for name, values in comparisons.items()}
    return {"bitwise_equal": all(item["bitwise_equal"] for item in result.values()),
            "fields": result, "checkpoint_ids": [meta_l["checkpoint_id"], meta_r["checkpoint_id"]]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--data", type=Path, help="Dataset root with one Train and one Validation shard")
    data.add_argument("--parquet", type=Path, help="Train shard inside a standard Train/Validation dataset root")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--length", type=int, required=True,
                        help=f"Actual context per update; acceptance ladder is {LENGTHS}")
    parser.add_argument("--steps", type=int, default=1, help="Frozen total updates for both arms")
    parser.add_argument("--compare-resume", action="store_true", help="Compare fresh updates with a step-1 crash/restart")
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--compute-dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--tokenizer", type=Path, help="Existing snapshot directory")
    parser.add_argument("--vocab-size", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.length < 64 or args.steps < 1 or (args.compare_resume and args.steps < 2):
        parser.error("Require context >=64, positive steps, and at least two updates when comparing resume")
    if args.length == max(LENGTHS) and (args.steps < 3 or not args.compare_resume):
        parser.error("The million-token acceptance requires at least three updates and --compare-resume")
    dtype = args.compute_dtype or ("bfloat16" if args.device == "cuda" else "float32")
    dataset, splits = _dataset_paths(args.data, args.parquet)
    work = args.work.resolve()
    case = work / str(args.length)
    work.mkdir(parents=True, exist_ok=True)
    tokenizer_dir = args.tokenizer.resolve() if args.tokenizer is not None else work / "tokenizer"
    env = {key: value for key, value in os.environ.items()
           if key not in ("RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE", "NANOCHAT_TOKENIZER_DIR",
                          "NANOCHAT_TRAIN_OPS", "NANOCHAT_TRIAL_RESULT")}
    env.update(NANOCHAT_OFFLINE="1", WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NANOCHAT_STRICT_REPLAY="1", NANOCHAT_MEASURE_CUDA="1", PYTHONUNBUFFERED="1",
               NANOCHAT_BASE_DIR=str(work))
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if not tokenizer_dir.exists() and args.tokenizer is None and not args.verify_existing:
        _invoke(["-m", "scripts.tok_train", "--dataset-path", str(dataset), "--output-dir", str(tokenizer_dir),
                 "--vocab-size", str(args.vocab_size)], work, env, "tokenizer")
    tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)
    tokenizer_identity = tokenizer_sha256(tokenizer)
    plan = {"version": 1, "dataset": splits, "tokenizer_sha256": tokenizer_identity, "dtype": dtype,
            "device": args.device, "length": args.length, "steps": args.steps, "compare_resume": args.compare_resume,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "source_sha256": source_fingerprint(ROOT)["sha256"]}
    arms = ["full", "resumed"] if args.compare_resume else ["full"]
    if args.verify_existing:
        previous = json.loads((case / "result.json").read_bytes())
        if previous.get("plan") != plan:
            raise ValueError("Existing long-context evidence does not match this plan")
        jobs = previous["jobs"]
        expected_jobs = {"full": 0, "interrupted": INTERRUPTED, "restart": 0} if args.compare_resume else {"full": 0}
        if ({key: item["exit_code"] for key, item in jobs.items()} != expected_jobs
                or any(_sha256(Path(item["log"])) != item["log_sha256"] for item in jobs.values())):
            raise ValueError("Missing or unsuccessful original long-context subprocess")
    else:
        case.mkdir()
        _write_json(case / "plan.json", plan)
        options = [
            "--dataset-path", str(dataset), f"--device-type={args.device}", "--training-mode=single",
            f"--compute-dtype={dtype}", "--attention=gdn", "--attention-backend=sdpa",
            "--full-sequence-backend=standard", "--text-profile=native", "--depth=1",
            "--aspect-ratio=32", "--head-dim=32", "--ffn-align=32", "--embedding-precision=C",
            f"--max-seq-len={args.length}", "--device-batch-size=1", f"--total-batch-size={args.length}",
            f"--num-iterations={args.steps}", "--independent-documents", "--reject-cross-split-duplicates",
            "--packing-policy=obfd", "--packing-buffer-size=1", "--shuffle-buffer-size=0",
            "--track-packed-refs", "--no-prefetch", "--eval-every=1", "--eval-final-only",
            f"--eval-tokens={args.length}", "--core-metric-every=-1", "--sample-every=-1",
            "--warmup-steps=0", "--warmdown-ratio=0", "--weight-decay=0", "--model-seed=42",
            "--data-shuffle-seed=42", "--save-every=1", f"--model-tag={TAG}", "--cuda-graph=off",
            "--compile-projection=off", "--compile-rmsnorm=off", "--tune-gemm=off", "--grouped-gemm=off",
            "--moe-fusion=off", "--fused-ce=off", "--tokenized-cache-dir", str(case / "token_cache"),
        ]
        env["NANOCHAT_TOKENIZER_DIR"] = str(tokenizer_dir)
        jobs = {}
        for name, arm, stop, expected in (("full", "full", 0, 0), ("interrupted", "resumed", 1, INTERRUPTED),
                                          ("restart", "resumed", 0, 0)):
            if arm not in arms:
                continue
            target = case / arm
            target.mkdir(exist_ok=True)
            cmd = ["-c", "from scripts.accept_real_long_context import _train_worker; "
                   "import sys; _train_worker(sys.argv[1], int(sys.argv[2]), sys.argv[3:])",
                   str(target), str(stop), *options, "--exposure-audit-dir", str(target / "exposure")]
            if name == "restart":
                cmd.append("--resume-from-step=1")
            jobs[name] = _invoke(cmd, case, {**env, "NANOCHAT_BASE_DIR": str(target)}, name, expected)
            jobs[name]["log_sha256"] = _sha256(Path(jobs[name]["log"]))
            if stop:
                _checkpoint(target, stop)

    rows = [_updates(case / arm, args.length, args.steps) for arm in arms]
    checkpoints = [_checkpoint(case / arm, args.steps) for arm in arms]
    for _, _, meta, _ in checkpoints:
        state = meta["dataloader"]["states"][0]
        if (state["version"] != 3 or state["config"]["packing_algorithm"] != "obfd_window_v1"
                or meta["tokenizer"]["sha256"] != tokenizer_identity
                or meta["model_config"]["sequence_len"] != args.length
                or meta["model_config"]["attention_variant"] != "gdn"
                or not meta["optimization_run"]["final_evaluation_complete"]):
            raise ValueError("Long-context checkpoint differs from the requested OBFD and validation contract")
    coverage = _coverage(rows[0])
    if coverage["longest_contiguous_supervised_tokens"] != args.length:
        raise ValueError("No update covered the requested number of real contiguous targets")
    comparison = _compare(*checkpoints, *rows) if args.compare_resume else None
    meta = checkpoints[0][2]
    result = {"plan": plan, "jobs": jobs, "updates": rows[0], "coverage": coverage,
              "checkpoint_dir": str(case / "full" / "base_checkpoints" / TAG), "checkpoint_step": args.steps,
              "checkpoint_id": meta["checkpoint_id"], "comparison": comparison,
              "model_config": meta["model_config"], "parameter_count": meta["training_budget"]["parameter_count"],
              "precision_report": meta["precision_report"], "validation": meta["validation_details"],
              "cache_database_count": len(list((case / "token_cache").glob("*.sqlite3"))),
              "loader_version": 3, "packing_policy": "obfd_window_v1"}
    if comparison is not None and not comparison["bitwise_equal"]:
        if not args.verify_existing:
            _write_json(case / "result.json", result)
        raise RuntimeError(f"Long-context continuation differs. See {case / 'result.json'}")
    if args.verify_existing and result != previous:
        raise ValueError("Reconstructed long-context evidence differs from the recorded result")
    if not args.verify_existing:
        _write_json(case / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
