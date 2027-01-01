"""Single-device acceptance orchestration with input-bound completion records."""

import argparse
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from uuid import uuid4
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 2
BASE_TAG = "lccc-base-1000-obfd-run3"
HISTORICAL_TOKENIZER_SHA256 = "1cc33265e9b2c944cb4ad2e32e868fb6d58c098e71a37e742e2db8a0da86b7d6"
HISTORICAL_TORCH = "2.4.0+cu121"
HISTORICAL_CUDA = "12.1"
HISTORICAL_GPU = "geforce rtx 3090"
LM_HEAD_FP32_BOUNDS = {"weight_gradient": 1e-6, "input_gradient": .005}
LONG_LENGTHS = (8192, 32768, 131072, 524288, 1048576)
RETRIEVAL_LENGTHS = (128, 512, 2048, *LONG_LENGTHS)
TRAJECTORY_BOUNDS = {"loss": .02, "logits": .02, "gradients": .02, "grad_norm": .02,
                     "delta": .075, "adam_variance": .05}
SFT_EPSILON_TEST = "test_bf16_sft_adamw_epsilon_is_checkpointed_and_replayed"
RESUME43_METRICS = {"full": "continuous_100_metrics.jsonl", "crash": "interrupted_50_metrics.jsonl",
                    "resume": "resumed_50_metrics.jsonl"}
RESUME43_REPORTS = ("resume43m_config.json", "checkpoint_manifest.json", "checkpoint_comparison.json",
                   "next_batch_comparison.json", "determinism_comparison.json", "run_execution.json")
STAGE_DEPS = {
    "environment": (),
    "collect": (),
    "data": (),
    "tokenizer": (),
    "packing": ("environment", "data", "tokenizer"),
    "numerics": ("environment",),
    "numerics-backends": ("environment",),
    "resume43": ("environment", "data", "tokenizer", "packing", "numerics"),
    "base": ("environment", "data", "tokenizer", "packing", "numerics", "resume43"),
    "evaluate": ("base",),
    "long": ("environment",),
    "retrieval": ("long",),
    "regression": ("collect",),
}
DATASET_STAGES = {"data", "tokenizer", "packing", "resume43", "base", "evaluate"}
HOST_STAGES = {"data", "tokenizer", "collect"}


class StageFailure(RuntimeError):
    def __init__(self, message, exit_code=1):
        super().__init__(message)
        self.exit_code = exit_code


class Interrupted(KeyboardInterrupt):
    def __init__(self, exit_code=130):
        super().__init__(f"Interrupted (exit {exit_code})")
        self.exit_code = exit_code
        self.child_exit = None


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_record(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        size = stream.tell()
    return {"bytes": size, "sha256": h.hexdigest()}


def read_json(path):
    def pairs(items):
        record = {}
        for key, value in items:
            if key in record:
                raise ValueError(f"Duplicate JSON field {key!r} in {path}")
            record[key] = value
        return record

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)
    digest(value)  # Reject nonfinite JSON numbers, including overflow.
    return value


def publish_json(path, value, *, exclusive=False):
    temporary = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def inventory(directory, suffixes):
    files = sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix in suffixes)
    return {path.relative_to(directory).as_posix(): file_record(path) for path in files}


def source_state():
    files = {}
    for name in ("nanochat", "scripts", "runs", "tests", "eval", "tasks", "data", "configs", "experiments",
                 "advanced_llm", "research"):
        files.update({f"{name}/{path}": record for path, record in inventory(
            ROOT / name, {".py", ".sh", ".json", ".yaml", ".yml", ".toml", ".tsv", ".txt", ".jsonl"}
        ).items()})
    files.update({f"docs/{path}": record for path, record in inventory(ROOT / "docs", {".py"}).items()})
    for name in ("pyproject.toml", "uv.lock", ".python-version", ".gitmodules", "conftest.py",
                 "docs/regression-audit-policy.md"):
        path = ROOT / name
        if path.is_file():
            files[name] = file_record(path)
    git = shutil.which("git")
    commit = None
    if git:
        result = subprocess.run([git, "-c", f"safe.directory={ROOT}", "rev-parse", "HEAD"],
                                cwd=ROOT, capture_output=True, text=True)
        if result.returncode == 0:
            commit = result.stdout.strip()
    return {"commit": commit, "files": files, "sha256": digest(files)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def now():
    return datetime.now(timezone.utc).isoformat()


def token_id(value, size):
    return isinstance(value, str) and len(value) == size and re.fullmatch(r"[0-9a-f]+", value)


def recorded_command(argv):
    redacted = []
    hide_next = False
    for arg in argv:
        if hide_next:
            redacted.append("[redacted]")
            hide_next = False
            continue
        option, separator, _ = arg.partition("=")
        if option.startswith("--") and re.search(r"(?:password|api[-_]?key|secret|access[-_]?token|auth[-_]?token)$", option, re.I):
            hide_next = not separator
            arg = option + ("=[redacted]" if separator else "")
        redacted.append(arg)
    return redacted


def require_lm_head_reference(report):
    require(report.get("scope") == "bf16_lm_head_backward", "Unrecognized numerical comparison")
    dw = report["dw_vs_quantized_fp32"]["relative_l2"]
    dx = report["dx_vs_quantized_fp32"]["relative_l2"]
    require(all(finite_number(value) and value >= 0 for value in (dw, dx)),
            "LM-head same-input FP32 errors must be finite, nonnegative numbers")
    dw_bound = LM_HEAD_FP32_BOUNDS["weight_gradient"]
    dx_bound = LM_HEAD_FP32_BOUNDS["input_gradient"]
    require(dw <= dw_bound and dx <= dx_bound,
            f"BF16 LM-head preregistered relative L2 bounds exceeded: dW={dw:.12g} (limit {dw_bound:g}), "
            f"dX={dx:.12g} (limit {dx_bound:g})")


def potential_resume(path):
    return path.is_dir() and any(path.glob("meta_*.json"))


def checkpoint(dest, tag, step, *, final=True, verify_files=True, stat=file_record):
    directory = dest / "base_checkpoints" / tag
    meta = directory / f"meta_{step:06d}.json"
    data = read_json(meta)
    require(type(data["step"]) is int and data["step"] == step and data["optimizer_ranks"] == [0]
            and token_id(data["checkpoint_id"], 32)
            and token_id(data["tokenizer"]["sha256"], 64), "Checkpoint is not an exact single-rank state")
    files = [meta, directory / "labels.json", directory / f"model_{step:06d}.pt",
             directory / f"optim_{step:06d}_rank0.pt"]
    files.append(directory / "tokenizers" / f"{data['tokenizer']['sha256']}.json")
    if final:
        require(data["optimization_run"]["status"] == "complete"
                and data["optimization_run"]["final_evaluation_complete"] is True,
                "Checkpoint is not a validated terminal state")
        require(read_json(files[1])["final"] == {"step": step, "checkpoint_id": data["checkpoint_id"]},
                "Invalid final label")
    else:
        files.remove(files[1])
    if verify_files:
        manifest = data["checkpoint_manifest"]
        binary = [path for path in files if path.suffix == ".pt"]
        expected = [{"path": path.name, "size": status["bytes"], "sha256": status["sha256"]}
                    for path in binary if (status := stat(path))]
        require(manifest == {"version": 2, "files": expected}
                and all(row["size"] > 0 for row in expected), "Checkpoint weights or optimizer failed manifest verification")
        require(stat(files[-1])["sha256"] == data["tokenizer"]["sha256"]
                and isinstance(read_json(files[-1]), dict), "Checkpoint Tokenizer digest or schema differs")
    return data, files


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            digest(row)
            yield row


def require_updates(records, steps):
    require(list(row["step"] for row in records) == list(range(1, steps + 1))
            and all(type(row["step"]) is int for row in records), "Incomplete, duplicated or skipped optimization updates")
    require(all(finite_number(row["loss_per_target"]) and type(row["valid_targets"]) is int
                and 0 < row["valid_targets"] <= 4096 and row["nominal_tokens"] == 4096
                and row["timing_scope"] == "synchronized_update" for row in records),
            "Training metric contains invalid loss, target count or timing")
    require(records[-1]["lr_multiplier"] == .05, "Last actual update did not use the .05 schedule multiplier")


def updates(dest, tag, steps):
    records = []
    logs = sorted((dest / "base_checkpoints" / tag / "run_records").glob("*/*/events.jsonl"))
    for log in logs:
        records.extend(row for row in jsonl(log) if row["event"] == "update")
    records.sort(key=lambda row: row["step"])
    require_updates(records, steps)
    return records, [*logs, *(log.with_name("manifest.json") for log in logs)]


def read_junit(path, *, require_executed=False):
    root = ElementTree.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    counts = {key: sum(int(suite.get(key, 0)) for suite in suites) for key in ("tests", "failures", "errors", "skipped")}
    cases = [case for suite in suites for case in suite.findall("testcase")]
    require(len(cases) == counts["tests"] > 0
            and not any(case.find("error") is not None or case.find("failure") is not None for case in cases)
            and sum(case.find("skipped") is not None for case in cases) == counts["skipped"]
            and counts["errors"] == counts["failures"] == 0, f"Invalid test result: {path}")
    require(counts["skipped"] < counts["tests"], "All collected tests were skipped")
    if require_executed:
        require(counts["skipped"] == 0, "Required numerical tests were skipped")
    return counts


def require_evaluation(value, meta, split, step):
    expected_shards = [{"path": row["path"], "sha256": row["sha256"]}
                       for row in meta["training_data_identity"]["shards"] if row["split"] == split]
    require(value["protocol"] == "base-full-split-v1" and value["step"] == step
            and value["checkpoint_id"] == meta["checkpoint_id"] and value["split"] == split
            and value["tokenizer_sha256"] == meta["tokenizer"]["sha256"]
            and bool(expected_shards) and value["split_shards"] == expected_shards
            and token_id(value["data_fingerprint_sha256"], 64)
            and (split != "val" or value["data_fingerprint_sha256"] == meta["validation_data_fingerprint"])
            and value["split_exhausted"] is True
            and all(type(value[key]) is int and value[key] > 0 for key in ("valid_targets", "scored_bytes"))
            and all(finite_number(value[key]) and value[key] >= 0
                    for key in ("bpb", "cross_entropy", "perplexity", "loss_nats_sum")),
            f"{split} is not a complete evaluation of the frozen checkpoint")
    return {key: value[key] for key in ("checkpoint_id", "valid_targets", "scored_bytes", "bpb",
                                        "cross_entropy", "perplexity", "loss_nats_sum")}


def validate_bf16_trajectories(junit):
    reports = [json.loads(prop.attrib["value"]) for prop in ElementTree.parse(junit).iter("property")
               if prop.get("name") == "bf16_three_way"]
    digest(reports)
    require(len(reports) == 3 and {(row["phase"], row["kv_heads"]) for row in reports} ==
            {("base", 2), ("sft", 2), ("sft", 1)}, "Missing BASE/SFT MHA/GQA BF16 trajectories")
    results = []
    for row in reports:
        require(row["query_heads"] == 2 and row["bounds"] == TRAJECTORY_BOUNDS and row["replayed_steps"] == [3, 4]
                and [metric["step"] for metric in row["steps"]] == [1, 2, 3, 4], "Invalid BF16 trajectory contract")
        for metric in row["steps"]:
            require(type(metric["valid_targets"]) is int and metric["valid_targets"] > 0
                    and isinstance(metric["gradient_dtypes"], list) and bool(metric["gradient_dtypes"])
                    and set(metric["gradient_dtypes"]) <= {"torch.float32", "torch.bfloat16"}
                    and finite_number(metric["clip"]) and 0 < metric["clip"] <= 1
                    and set(metric["comparisons"]) == {"B_vs_A", "C_vs_B", "C_vs_A"}, "Invalid BF16 trajectory update")
            for comparisons in metric["comparisons"].values():
                require(comparisons.keys() == {*TRAJECTORY_BOUNDS, "optimizer_state", "weights"},
                        "Incomplete BF16 trajectory metrics")
                for name, error in comparisons.items():
                    require(error["nan"] == error["inf"] == 0 and all(
                        finite_number(error[field]) and error[field] >= 0 for field in ("max_abs", "mean_abs")),
                        "Nonfinite BF16 trajectory metrics")
                    if metric["step"] == 1 and name in TRAJECTORY_BOUNDS:
                        require(finite_number(error["relative_l2"]) and 0 <= error["relative_l2"] < TRAJECTORY_BOUNDS[name],
                                f"BF16 trajectory exceeds the frozen {name} limit")
        results.append({"phase": row["phase"], "kv_heads": row["kv_heads"], "updates": 4,
                        "replayed_steps": row["replayed_steps"]})
    return results


def worker(argv):
    """Run probes under the same selected interpreter as the training processes."""
    import torch

    task, output, *arguments = argv
    output = Path(output)
    if task == "environment":
        from scripts.cloud_torch24_compat import probe_runtime
        device, expected_gpu = arguments
        runtime = probe_runtime(mode="auto")
        details = {"runtime": runtime, "python": sys.version, "python_executable": sys.executable,
                   "cuda": torch.version.cuda, "device": device, "gpu": None}
        if device == "cuda":
            require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                    "Exactly one visible CUDA device is required")
            require(torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported(),
                    "Native CUDA BF16 is unavailable")
            details["gpu"] = torch.cuda.get_device_name()
            require(not expected_gpu or expected_gpu.casefold() in details["gpu"].casefold(),
                    f"Expected GPU {expected_gpu!r}, found {details['gpu']!r}")
            details["gpu_capability"] = list(torch.cuda.get_device_capability())
            details["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        modules = {name: Path(importlib.util.find_spec(name).origin).resolve()
                   for name in ("scripts.base_train", "nanochat.dataloader", "nanochat.tokenizer")}
        for path in modules.values():
            require(path.is_relative_to(ROOT), f"Import escaped candidate checkout: {path}")
        details["modules"] = {name: str(path) for name, path in modules.items()}
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        x = torch.randn((1, 2, 8, 32), device=device, dtype=dtype, requires_grad=True)
        y = torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)
        y.float().square().mean().backward()
        require(y.dtype == dtype and x.grad is not None
                and bool(torch.isfinite(y).all() and torch.isfinite(x.grad).all()) and x.grad.count_nonzero().item() > 0,
                "Actual SDPA forward/backward probe failed")
        details["sdpa_dtype"] = str(dtype)
        details["probe"] = "finite_forward_and_nonzero_finite_backward"
    elif task == "tokenizer":
        from nanochat.tokenizer import RustBPETokenizer, tokenizer_sha256
        directory, expected = arguments
        tokenizer = RustBPETokenizer.from_directory(directory)
        vocab = tokenizer.get_vocab_size()
        require(vocab == int(expected), f"Expected {expected} vocabulary entries, found {vocab}")
        texts = ["中文分词，English 123！", "空格\t换行\n", "emoji🙂𠮷 unicode café"]
        for value in texts:
            require(tokenizer.decode(tokenizer.encode(value)) == value, f"Tokenizer round trip changed {value!r}")
        details = {"actual_vocab": vocab, "directory": directory, "probes": len(texts),
                   "snapshot_sha256": file_record(Path(directory) / "tokenizer.json")["sha256"],
                   "tokenizer_sha256": tokenizer_sha256(tokenizer)}
    elif task == "checkpoint":
        from nanochat.checkpoint_manager import _verify_candidate_checkpoint
        directory, step = arguments
        meta = _verify_candidate_checkpoint(Path(directory), int(step), purpose="resume")
        details = {"checkpoint_id": meta["checkpoint_id"], "step": meta["step"]}
    else:
        raise ValueError(f"Unknown worker task {task!r}")
    publish_json(output, details)


def discover(python, compat_dir, cuda):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("NANOCHAT_") and key not in {
               "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "PYTHONOPTIMIZE", "PYTHONHOME"
           }}
    env.update(PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES=cuda, NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1",
               WANDB_MODE="disabled", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    probe_code = ("import importlib.metadata,json,sys,torch; "
                  "devices=torch.cuda.device_count(); properties=torch.cuda.get_device_properties(0) if devices else None; "
                  "print(json.dumps({'torch':torch.__version__,'torch_file':torch.__file__,"
                  "'python':sys.executable,'packages':sorted((d.metadata['Name'],d.version) "
                  "for d in importlib.metadata.distributions() if d.metadata['Name']),"
                  "'cuda':torch.version.cuda,'gpu':properties.name if properties else None,"
                  "'cuda_device_count':devices,'gpu_memory_bytes':properties.total_memory if properties else None}))")
    result = subprocess.run([python, "-c", probe_code], cwd=ROOT, env=env, text=True, capture_output=True)
    if result.returncode != 0:
        raise StageFailure(f"Cannot import Torch under {python}: {result.stderr.strip()}", result.returncode)
    runtime = json.loads(result.stdout)
    if runtime["torch"].startswith("2.4."):
        shim = compat_dir / "sitecustomize.py"
        require(shim.is_file(), f"Torch 2.4 requires a compatibility shim: {shim}")
        runtime["compatibility"] = {"path": str(shim), **file_record(shim)}
        env.update(NANOCHAT_TORCH24_COMPAT="1", PYTHONPATH=os.pathsep.join((str(compat_dir), str(ROOT))))
    else:
        runtime["compatibility"] = None
    return env, runtime


def require_historical_base(runtime, plan, dataset):
    gpu = (runtime.get("gpu") or "").casefold().removeprefix("nvidia ")
    memory = runtime.get("gpu_memory_bytes")
    require(runtime.get("torch") == HISTORICAL_TORCH and runtime.get("cuda") == HISTORICAL_CUDA
            and runtime.get("compatibility") and runtime.get("cuda_device_count") == 1
            and gpu == HISTORICAL_GPU and type(memory) is int and memory >= 23 * (1 << 30),
            "Formal Run3 requires one RTX 3090 24 GB and Torch 2.4.0+cu121 with the CUDA 12.1 adapter")
    require(plan is not None, "Formal Run3 requires the archival plan with a frozen dataset inventory SHA-256")
    plan_record = read_json(plan)
    profile = plan_record.get("formal_run3") if isinstance(plan_record, dict) else None
    original_dataset = profile.get("dataset_inventory_sha256") if isinstance(profile, dict) else None
    require(token_id(original_dataset, 64) and original_dataset == dataset["sha256"],
            "Formal Run3 dataset inventory differs from the archival plan SHA-256")


class Runner:
    def __init__(self, args, env, runtime, source):
        self.args = args
        self.python = runtime["python"]
        self.env = env
        self.runtime = runtime
        self.source = source
        self.work = args.work
        self.stages = self.work / "stages"
        self.run_id = getattr(args, "run_id", uuid4().hex)

    def stage_inputs(self, stage):
        args = self.args
        host = stage in HOST_STAGES
        host_runtime = {key: value for key, value in self.runtime.items()
                        if key not in {"cuda_device_count", "gpu_memory_bytes"}}
        bound = {"protocol": PROTOCOL, "source_sha256": self.source["sha256"],
                 "runtime": {**host_runtime, "gpu": None} if host else self.runtime,
                 "device": "cpu" if host else args.device, "qualification": args.qualification,
                 "expected_gpu": None if host else args.expected_gpu,
                 "cuda_visible_devices": "" if host or args.device == "cpu" else args.cuda_visible_devices}
        for name in STAGE_DEPS[stage]:
            prior = self.verify(name)
            bound.setdefault("dependencies", {})[name] = digest(prior)
            if stage == "evaluate" and name == "base":
                root = self.attempt_path("base", prior["attempt"]) / "run"
                metadata = read_json(root / "base_checkpoints" / BASE_TAG / "meta_001000.json")
                bound["input_checkpoint_id"] = metadata["checkpoint_id"]
        if stage in DATASET_STAGES:
            require(args.dataset is not None and args.dataset.is_dir(), f"{stage} requires --dataset")
            bound["dataset"] = self.inputs(args.dataset, (".parquet", ".json", ".jsonl"))
        if stage in DATASET_STAGES - {"data"}:
            require(args.tokenizer is not None and (args.tokenizer / "tokenizer.json").is_file(),
                    f"{stage} requires --tokenizer containing tokenizer.json")
            bound["tokenizer"] = self.inputs(args.tokenizer, (".json", ".pt", ".txt", ".dict"))
            bound["expected_vocab"] = args.expected_vocab
            if args.qualification == "formal":
                require(args.expected_vocab == 16384 and
                        bound["tokenizer"]["files"]["tokenizer.json"]["sha256"] == HISTORICAL_TOKENIZER_SHA256,
                        "Formal history requires the archived 16,384-token tokenizer.json SHA-256")
        if stage in ("base", "packing", "resume43"):
            require(args.device == "cuda", f"{stage} needs the CUDA acceptance profile")
            if args.qualification == "formal":
                require_historical_base(self.runtime, args.plan, bound["dataset"])
            bound["model_config"] = self.base_options()
            bound["external_plan"] = (
                {"path": str(args.plan), **file_record(args.plan)} if args.plan else None
            )
        if stage in ("long", "retrieval"):
            require(args.device == "cuda", f"{stage} requires CUDA")
            long_data = args.long_data or (args.long_parquet.parent.parent if args.long_parquet else None)
            require(long_data is not None and long_data.is_dir(), f"{stage} requires --long-data")
            bound["long_dataset"] = self.inputs(long_data, (".parquet", ".json", ".jsonl"))
            if args.long_parquet:
                require(args.long_parquet.is_file() and args.long_parquet.is_relative_to(long_data),
                        "--long-parquet must name a shard inside --long-data")
                bound["long_parquet"] = str(args.long_parquet)
        if stage == "regression":
            require(args.excluded_tests is not None,
                    "Full single-device regression needs --excluded-tests with reviewed exact node IDs")
            bound["exclusions"] = {"path": str(args.excluded_tests), **file_record(args.excluded_tests)}
        return bound

    def inputs(self, directory, suffixes):
        files = inventory(directory, suffixes)
        require(bool(files), f"No matching input files inside {directory}")
        return {"path": str(directory), "files": files, "sha256": digest(files)}

    def record_path(self, stage):
        return self.stages / f"{stage}.json"

    def verify(self, stage, inputs=None):
        record = read_json(self.record_path(stage))
        if inputs is None:
            inputs = self.stage_inputs(stage)
        self.validate_receipt(stage, record, inputs)
        attempt = self.attempt_path(stage, record["attempt"])
        archived = attempt / f"receipt-{record['receipt_id']}.json"
        require(archived.resolve() == archived and read_json(archived) == record,
                f"Archived terminal receipt differs for {stage}")
        return record

    def validate_receipt(self, stage, record, inputs, *, stored_verdict=True):
        require(record.get("protocol") == PROTOCOL and record.get("stage") == stage
                and record.get("status") == "passed" and type(record.get("exit_code")) is int
                and record["exit_code"] == 0 and record.get("inputs_sha256") == digest(inputs)
                and record.get("inputs") == inputs and record.get("run_id") == self.run_id
                and token_id(record.get("receipt_id"), 32), f"Stale or incomplete evidence for {stage}")
        require(record.get("started_at") <= record.get("finished_at")
                and record.get("binding") == self.stage_binding(inputs), f"Missing evidence provenance for {stage}")
        commands = record.get("commands")
        require(isinstance(commands, list) and bool(commands), f"Missing commands for {stage}")
        require(all(isinstance(command.get("argv"), list) and command["argv"] and command["argv"][0] == self.python
                    and command.get("started_at") <= command.get("finished_at")
                    and type(command.get("exit_code")) is int and command["exit_code"] == 0
                    and "superseded" not in command and not command.get("error") for command in commands),
                f"Missing successful command exits for {stage}")
        files = record.get("artifacts")
        require(isinstance(files, dict) and bool(files), f"No evidence files for {stage}")
        attempt = self.attempt_path(stage, record["attempt"])
        for name, expected in files.items():
            path = (self.work / name).resolve()
            require(path == self.work / name and path.is_relative_to(attempt) and path.is_file()
                    and file_record(path) == expected,
                    f"Evidence changed for {stage}: {name}")
        require(len({command["log"] for command in commands}) == len(commands)
                and all(command["log"] in files and (not command.get("stdout") or command["stdout"] in files)
                        for command in commands), f"Missing original log for {stage}")
        verdict = self.validate_artifacts(stage, attempt, inputs, files)
        require(not stored_verdict or record.get("verdict") == verdict,
                f"Stored verdict differs from the original evidence for {stage}")
        return verdict

    def stage_binding(self, inputs):
        runtime = inputs["runtime"]
        return {"python": self.python, "torch": runtime.get("torch"), "cuda": runtime.get("cuda"),
                "gpu": runtime.get("gpu"), "source_sha256": self.source["sha256"],
                "configuration_sha256": digest({key: value for key, value in inputs.items()
                                                if key not in {"dataset", "tokenizer", "long_dataset",
                                                               "runtime", "source_sha256", "dependencies"}}),
                "dataset_sha256": inputs.get("dataset", inputs.get("long_dataset", {})).get("sha256"),
                "tokenizer_sha256": inputs.get("tokenizer", {}).get("files", {}).get("tokenizer.json", {}).get("sha256"),
                "input_checkpoint_id": inputs.get("input_checkpoint_id")}

    def validate_artifacts(self, stage, dest, inputs, files):
        def tracked(path):
            require(str(path.relative_to(self.work)) in files, f"Missing required evidence for {stage}: {path.name}")
            return path

        def evidence(name):
            return read_json(tracked(dest / name))

        def check_checkpoint(root, tag, step, *, final=True):
            def recorded_file(path):
                return files[str(tracked(path).relative_to(self.work))]

            metadata, paths = checkpoint(root, tag, step, final=final, stat=recorded_file)
            for path in paths:
                tracked(path)
            if "tokenizer" in inputs:
                require(metadata["tokenizer"]["sha256"] == self.stage_binding(inputs)["tokenizer_sha256"],
                        "Checkpoint Tokenizer differs from admitted snapshot")
            if "dataset" in inputs:
                dataset = Path(inputs["dataset"]["path"])
                shards = metadata["training_data_identity"]["shards"]
                recorded = {}
                for shard in shards:
                    name = Path(shard["path"]).relative_to(dataset).as_posix()
                    require(name not in recorded, "Duplicate bound checkpoint dataset shard")
                    recorded[name] = shard["sha256"]
                require(recorded == {name: entry["sha256"] for name, entry in inputs["dataset"]["files"].items()
                                     if name.endswith(".parquet")}, "Checkpoint dataset shards differ from the admitted bytes")
            return metadata

        if stage == "environment":
            report = evidence("environment.json")
            require(report["device"] == inputs["device"] and report["gpu"] == inputs["runtime"].get("gpu")
                    and report["python_executable"] == self.python and report["cuda"] == inputs["runtime"].get("cuda")
                    and report["runtime"]["torch_version"] == inputs["runtime"].get("torch")
                    and report["sdpa_dtype"] == ("torch.bfloat16" if inputs["device"] == "cuda" else "torch.float32")
                    and report["probe"] == "finite_forward_and_nonzero_finite_backward", "Invalid runtime probe")
            return {"device": report["device"], "gpu": report["gpu"], "sdpa_dtype": report["sdpa_dtype"]}
        if stage == "collect":
            report = evidence("collection.json")
            nodes = report["nodeids"]
            require(isinstance(nodes, list) and type(report["tests"]) is int and len(nodes) == report["tests"] > 0
                    and len(nodes) == len(set(nodes)) and all(re.match(r"^[^ :]+\.py::.+", node) for node in nodes),
                    "Invalid pytest collection schema or node counts")
            return {"tests": report["tests"]}
        if stage == "data":
            report = evidence("data_validation.json")
            counts = {}
            for split in ("train", "val", "test"):
                row = report["splits"][split]
                require(type(row["rows"]) is int and row["rows"] > 0 and all(type(row[key]) is int and row[key] == 0
                            for key in ("empty_text_rows", "whitespace_only_rows", "invalid_text_rows", "invalid_turn_rows")),
                        f"{split} failed accepted Parquet data checks")
                counts[split] = row["rows"]
            return {"rows": counts}
        if stage == "tokenizer":
            report = evidence("tokenizer_validation.json")
            require(report["directory"] == inputs["tokenizer"]["path"]
                    and report["snapshot_sha256"] == self.stage_binding(inputs)["tokenizer_sha256"]
                    and token_id(report["tokenizer_sha256"], 64) and report["probes"] == 3
                    and report["actual_vocab"] == inputs["expected_vocab"], "Invalid Tokenizer identity or round trips")
            return {"actual_vocab": report["actual_vocab"], "tokenizer_sha256": report["tokenizer_sha256"]}
        if stage in ("numerics", "numerics-backends"):
            scope = evidence("numerics_scope.json")
            name = "bf16_tests.xml" if stage == "numerics" else "bf16_backend_tests.xml"
            junit = tracked(dest / name)
            counts = read_junit(junit, require_executed=True)
            require(scope["pytest"]["counts"] == counts and isinstance(scope["pytest"]["targets"], list)
                    and bool(scope["pytest"]["targets"]), "Invalid numerical test scope or counts")
            result = {"scope": scope["scope"], "pytest": counts}
            if stage == "numerics":
                report = evidence("bf16_numerics.json")
                require_lm_head_reference(report)
                require(report["gpu"] == inputs["runtime"].get("gpu")
                        and report["torch_version"] == inputs["runtime"].get("torch")
                        and scope["lm_head_quantized_fp32_relative_l2_upper_bound"] == LM_HEAD_FP32_BOUNDS
                        and report["gradient_dtypes"] == {"dx": "torch.bfloat16", "dw": "torch.float32"},
                        "Missing current CUDA numerical identity, frozen limits or gradient dtypes")
                result["whole_model_trajectories"] = validate_bf16_trajectories(junit)
                require(any(case.get("name") == SFT_EPSILON_TEST
                            for case in ElementTree.parse(junit).iter("testcase")),
                        "Missing native BF16 SFT optimizer epsilon and restart test")
                result["lm_head_relative_l2"] = {key: report[f"{key}_vs_quantized_fp32"]["relative_l2"]
                                                 for key in ("dx", "dw")}
            return result
        if stage == "regression":
            return {"pytest": read_junit(tracked(dest / "regression.xml"))}
        if stage == "resume43":
            root = dest / "trajectory"
            report = read_json(tracked(root / "comparison.json"))
            require(report["comparison_protocol"] == 3 and report["planned_updates"] == 100
                    and report["interruption_step"] == 50 and report["bitwise_equal"] is True
                    and report["within_tolerance"] is True and report["tokenizer_same"] is True
                    and set(report["runs"]) == {"full", "crash", "resume"}
                    and all(report["runs"][name]["exit_code"] == rc for name, rc in
                            (("full", 0), ("crash", 75), ("resume", 0))), "43M exact restart gate did not pass")
            require(read_json(tracked(root / "checkpoint_comparison.json")) == report, "43M comparison artifacts disagree")
            execution = read_json(tracked(root / "run_execution.json"))
            plan = read_json(tracked(root / "resume43m_config.json"))
            runtime = report["runtime"]
            pids = {row["pid"] for row in report["runs"].values() if type(row["pid"]) is int and row["pid"] > 0}
            require(execution["runs"] == report["runs"] and execution["plan"] == plan and len(pids) == 3
                    and report["model_state_elements"] == 43_253_760 and report["optimizer_tensor_count"] > 0
                    and plan["protocol"] == 3 and plan["steps"] == 100 and plan["interrupt_step"] == 50
                    and plan["dataset_path"] == inputs["dataset"]["path"]
                    and plan["tokenizer_snapshot_sha256"] == self.stage_binding(inputs)["tokenizer_sha256"]
                    and plan["runtime"] == runtime and runtime["device"] == "cuda"
                    and runtime["gpu"]["name"] == inputs["runtime"]["gpu"]
                    and runtime["torch_version"] == inputs["runtime"]["torch"]
                    and runtime["cuda_build"] == inputs["runtime"]["cuda"]
                    and {"--device-type=cuda", "--training-mode=single", "--compute-dtype=bfloat16"} <= set(plan["command_arguments"]),
                    "43M execution runtime, inputs or process identities differ")
            all_metrics = {}
            for name, steps in (("full", range(1, 101)), ("crash", range(1, 51)), ("resume", range(51, 101))):
                outcome = report["runs"][name]
                log = tracked(root / f"{name}.log")
                trace = tracked(root / f"{name}.trace.jsonl")
                require(files[str(log.relative_to(self.work))]["sha256"] == outcome["log_sha256"]
                        and files[str(trace.relative_to(self.work))]["sha256"] == outcome["trace_sha256"],
                        f"43M {name} process evidence changed")
                rows = list(jsonl(trace))
                metrics = [row for row in rows if row["event"] == "update"]
                require(metrics == list(jsonl(tracked(root / RESUME43_METRICS[name])))
                        and [row["step"] for row in metrics] == list(steps)
                        and rows[0]["event"] == "runtime" and rows[0]["pid"] == outcome["pid"]
                        and all(rows[0][key] == value for key, value in runtime.items()), f"43M {name} trace differs from its run")
                for row in metrics:
                    stats = row["optimizer"]["statistics"]
                    require(type(row["step"]) is int and row["nominal_tokens"] == 4096
                            and type(row["valid_targets"]) is int and 0 < row["valid_targets"] <= 4096
                            and all(token_id(value, 64) for value in (*row["batch"].values(), row["packed_references_sha256"]))
                            and {"adamw", "muon"} == {group["kind"] for group in row["optimizer"]["groups"]}
                            and len(row["learning_rates"]) > 0
                            and all(finite_number(value) for value in (*row["learning_rates"], row["lr_multiplier"],
                                                                      row["loss_per_target"], row["loss_nats_sum"],
                                                                      stats["global_grad_norm"], stats["clip_coefficient"])),
                            f"Malformed 43M update evidence at step {row['step']}")
                source, = (row for row in rows if row["event"] == "source")
                manifest = tracked(Path(source["manifest_path"]))
                require(source["source_fingerprint"] == plan["source_fingerprint"] == report["source_fingerprint"]
                        and files[str(manifest.relative_to(self.work))]["sha256"] == source["manifest_sha256"],
                        f"43M {name} source evidence changed")
                all_metrics[name] = metrics
            require(all_metrics["full"] == all_metrics["crash"] + all_metrics["resume"]
                    and all_metrics["full"][-1]["lr_multiplier"] == .05, "43M continuous and restarted updates differ")
            manifests = read_json(tracked(root / "checkpoint_manifest.json"))
            require(manifests["final"] == report["checkpoint_identities"], "43M final checkpoint manifests disagree")
            for key, step in (("final", 100), ("boundary", 50)):
                for identity, name in zip(manifests[key], ("full", "resumed"), strict=True):
                    case = root / name
                    metadata = check_checkpoint(case, report["model_tag"], step, final=(step == 100))
                    meta_path = case / "base_checkpoints" / report["model_tag"] / f"meta_{step:06d}.json"
                    require(identity == {"step": step, "checkpoint_id": metadata["checkpoint_id"],
                                         "metadata_sha256": files[str(meta_path.relative_to(self.work))]["sha256"],
                                         "manifest": metadata["checkpoint_manifest"]},
                            "43M checkpoint identity differs from committed bytes")
            interrupted = manifests["boundary"][1]
            require(report["runs"]["crash"]["checkpoint"] == interrupted
                    and evidence("interrupted_checkpoint.json") == {"step": 50, "checkpoint_id": interrupted["checkpoint_id"]},
                    "43M interrupted checkpoint differs from the original process boundary")
            determinism = read_json(tracked(root / "determinism_comparison.json"))
            next_batch = read_json(tracked(root / "next_batch_comparison.json"))
            require(determinism["bitwise_equal"] is True and determinism["criterion"] == "bitwise"
                    and determinism["boundary"] == report["boundary_comparison"]
                    and determinism["final"] == report["comparison"]
                    and len(next_batch["subsequent_batches"]) == 3
                    and all(row["batch_equal"] is True and row["document_references_equal"] is True
                            for row in next_batch["subsequent_batches"]), "43M determinism or resumed next batch gate failed")
            return {"updates": 100, "comparison_protocol": 3, "gpu": runtime["gpu"]["name"],
                    "checkpoint_ids": [row["checkpoint_id"] for row in manifests["final"]],
                    "interruption_checkpoint_id": interrupted["checkpoint_id"], "bitwise_equal": True}
        if stage in ("base", "packing"):
            cases = (("run", BASE_TAG, 1000, "obfd"),) if stage == "base" else (
                ("fifo_bestfit", "pair-fifo_bestfit", 16, "fifo_bestfit"), ("obfd", "pair-obfd", 16, "obfd"))
            results = {}
            for name, tag, steps, policy in cases:
                root = dest / name
                plan = read_json(tracked(root / "acceptance_plan.json"))
                require(plan["inputs"] == inputs and plan["planned_updates"] == steps and plan["tag"] == tag
                        and plan["packing"] == policy, "Training plan or configuration differs")
                metadata = check_checkpoint(root, tag, steps)
                require(read_json(tracked(root / "training_config.json")) == metadata, "Stored training configuration differs")
                records, logs = updates(root, tag, steps)
                for log in logs:
                    tracked(log)
                metrics = [self.work / path for path in files if Path(path).parent == root.relative_to(self.work)
                           and re.fullmatch(r"metrics(?:-[0-9a-f]{32})?\.jsonl", Path(path).name)]
                require(len(metrics) == 1 and list(jsonl(metrics[0])) == records, "Training metrics differ from committed updates")
                proofs = [self.work / path for path in files if Path(path).parent == root.relative_to(self.work)
                          and re.fullmatch(r"verified_[0-9a-f]{32}\.json", Path(path).name)]
                require(len(proofs) == 1 and read_json(proofs[0]) == {"step": steps, "checkpoint_id": metadata["checkpoint_id"]},
                        "Training checkpoint verification differs")
                results[name] = {"updates": steps, "checkpoint_id": metadata["checkpoint_id"],
                                 "last_lr_multiplier": records[-1]["lr_multiplier"]}
                if stage == "base":
                    results[name]["intermediate_checkpoint_ids"] = [
                        check_checkpoint(root, tag, step, final=False)["checkpoint_id"] for step in (250, 500, 750)]
            if stage == "packing":
                comparison = evidence("packing_comparison.json")
                require(set(comparison) == set(results) and all(
                    row["measured_updates"] == 13 and all(finite_number(row[key]) and row[key] > 0 for key in
                    ("nominal_tokens_per_second", "valid_targets_per_second", "cpu_step_seconds"))
                    for row in comparison.values()), "Invalid paired packing metrics")
                return {"runs": results, "comparison": comparison}
            return results
        if stage == "evaluate":
            base = self.verify("base")
            root = self.attempt_path("base", base["attempt"]) / "run"
            meta, _ = checkpoint(root, BASE_TAG, 1000, verify_files=False)
            require(meta["checkpoint_id"] == inputs["input_checkpoint_id"], "Evaluation checkpoint changed")
            return {split: require_evaluation(evidence(f"{split}_metrics.json"), meta, split, 1000)
                    for split in ("val", "test")}
        if stage == "long":
            for length in LONG_LENGTHS:
                case = dest / "long" / str(length)
                report = evidence(f"long/{length}/result.json")
                steps = 3 if length == LONG_LENGTHS[-1] else 2
                require(report["coverage"]["longest_contiguous_supervised_tokens"] == length
                        and report["comparison"]["bitwise_equal"] is True
                        and [row["step"] for row in report["updates"]] == list(range(1, steps + 1))
                        and report["checkpoint_step"] == steps, f"Invalid long context result at {length}")
                jobs = report["jobs"]
                require({name: job["exit_code"] for name, job in jobs.items()} ==
                        {"full": 0, "interrupted": 75, "restart": 0},
                        f"Missing successful long-context process exits at {length}")
                for job in jobs.values():
                    log = Path(job["log"])
                    require(log.is_relative_to(case) and files[str(tracked(log).relative_to(self.work))]["sha256"] ==
                            job["log_sha256"], f"Original subprocess log changed at {length}")
                tag = "long-context"
                full = check_checkpoint(case / "full", tag, steps)
                resumed = check_checkpoint(case / "resumed", tag, steps)
                check_checkpoint(case / "resumed", tag, 1, final=False)
                require(report["checkpoint_dir"] == str(case / "full" / "base_checkpoints" / tag)
                        and report["checkpoint_id"] == full["checkpoint_id"]
                        and report["comparison"]["checkpoint_ids"] == [full["checkpoint_id"], resumed["checkpoint_id"]]
                        and all(meta["model_config"]["sequence_len"] == length for meta in (full, resumed)),
                        f"Long-context checkpoint identities differ at {length}")
            return {"lengths": list(LONG_LENGTHS)}
        if stage == "retrieval":
            rows = list(jsonl(tracked(dest / "retrieval_results.jsonl")))
            require([row["length"] for row in rows] == list(RETRIEVAL_LENGTHS)
                    and all(row["passed"] is True and row["fixed_hits"] == row["held_out_hits"] == 3
                            and row["independent"]["accuracy"] >= .9 for row in rows), "Invalid retrieval evidence")
            return {"lengths": list(RETRIEVAL_LENGTHS)}
        raise ValueError(f"Unknown stage: {stage}")

    def attempt_path(self, stage, attempt):
        require(isinstance(attempt, str) and re.fullmatch(r"[0-9a-f]{32}", attempt), "Invalid stage attempt ID")
        path = self.stages / stage / attempt
        require(path.resolve() == path, "Stage output directories may not be symlinks")
        return path

    def run(self, stage):
        inputs = self.stage_inputs(stage)
        if self.args.verify_existing:
            self.verify(stage, inputs)
            return
        path = self.record_path(stage)
        prior = None
        if path.exists():
            require(self.args.resume, f"{stage} already has evidence. Use --resume or --verify-existing")
            prior = read_json(path)
            if prior.get("status") == "passed":
                try:
                    self.verify(stage, inputs)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    print(f"[acceptance] rerunning {stage}: {error}", file=sys.stderr, flush=True)
                else:
                    print(f"[acceptance] reusing {stage}", flush=True)
                    return
            if prior.get("status") == "running" and prior.get("run_id") == self.run_id:
                attempt = self.attempt_path(stage, prior["attempt"])
                archived = attempt / f"receipt-{prior['receipt_id']}.json"
                if archived.is_file():
                    prior = read_json(archived)
                else:
                    prior.update(status="interrupted", error="Previous runner ended before publishing a terminal receipt",
                                 finished_at=now())
                    publish_json(archived, prior, exclusive=True)
        restart = (stage == "base" and prior and prior.get("protocol") == PROTOCOL
                   and prior.get("run_id") == self.run_id
                   and prior.get("inputs") == inputs and prior.get("status") in ("failed", "interrupted")
                   and potential_resume(self.attempt_path(stage, prior["attempt"]) / "run" / "base_checkpoints" / BASE_TAG))
        attempt_id = prior["attempt"] if restart else uuid4().hex
        dest = self.attempt_path(stage, attempt_id)
        if not restart:
            dest.mkdir(parents=True)
        receipt_id = uuid4().hex
        record = {"protocol": PROTOCOL, "run_id": self.run_id, "stage": stage, "attempt": attempt_id,
                  "receipt_id": receipt_id, "status": "running", "started_at": now(), "finished_at": None,
                  "exit_code": None, "inputs_sha256": digest(inputs), "inputs": inputs,
                  "binding": self.stage_binding(inputs), "commands": []}
        publish_json(path, record)
        ordinal = max((int(log.stem.partition("-")[2]) for log in dest.glob("command-*.log")
                       if log.stem.partition("-")[2].isdigit()), default=0)

        def launch(argv, *, stdout=None, extra_env=None):
            nonlocal ordinal
            argv = [self.python, *map(str, argv)]
            ordinal += 1
            log = dest / f"command-{ordinal:03d}.log"
            command = {"argv": recorded_command(argv), "log": str(log.relative_to(self.work)), "exit_code": None,
                       "attempt": attempt_id, "started_at": now(), "finished_at": None,
                       "stdout": str(stdout.relative_to(self.work)) if stdout else None}
            record["commands"].append(command)
            publish_json(path, record)
            env = {**self.env, "CUDA_VISIBLE_DEVICES": inputs["cuda_visible_devices"],
                   "NANOCHAT_BASE_DIR": str(dest / "cache"), **(extra_env or {})}
            try:
                with log.open("xb") as stream:
                    if stdout:
                        with stdout.open("xb") as out:
                            command["exit_code"] = self.process(argv, env, out, stream)
                            out.flush()
                            os.fsync(out.fileno())
                    else:
                        command["exit_code"] = self.process(argv, env, stream, subprocess.STDOUT)
                    stream.flush()
                    os.fsync(stream.fileno())
            except Interrupted as error:
                command["exit_code"] = error.child_exit
                raise
            except OSError as error:
                command["error"] = str(error)
                raise
            finally:
                command["finished_at"] = now()
            rc = command["exit_code"]
            publish_json(path, record)
            if rc:
                raise StageFailure(f"{stage} command exited {rc}. See {log}", rc if rc > 0 else 128 - rc)
            return log

        try:
            artifacts = set(self.execute(stage, dest, launch, inputs, restart=bool(restart)))
            for command in record["commands"]:
                artifacts.add(self.work / command["log"])
                if command["stdout"]:
                    artifacts.add(self.work / command["stdout"])
            record["artifacts"] = {str(item.relative_to(self.work)): file_record(item) for item in sorted(artifacts)}
            require(source_state()["sha256"] == self.source["sha256"], "Candidate source changed during the stage")
            require(self.stage_inputs(stage) == inputs, "Stage inputs changed during execution")
            record.update(status="passed", exit_code=0, finished_at=now())
            record["verdict"] = self.validate_receipt(stage, record, inputs, stored_verdict=False)
            if stage == "environment":
                publish_json(self.work / "environment.json", read_json(dest / "environment.json"))
        except BaseException as error:
            record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                          exit_code=getattr(error, "exit_code", 130 if isinstance(error, KeyboardInterrupt) else 1),
                          error=str(error), finished_at=now())
            self.seal(path, dest, record)
            raise
        self.seal(path, dest, record)

    def seal(self, path, dest, record):
        publish_json(dest / f"receipt-{record['receipt_id']}.json", record, exclusive=True)
        publish_json(path, record)

    @staticmethod
    def process(argv, env, stdout, stderr):
        with subprocess.Popen(argv, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, start_new_session=True) as child:
            try:
                return child.wait()
            except KeyboardInterrupt as error:
                interruption = error if isinstance(error, Interrupted) else Interrupted()
                # Stage drivers can launch their own training subprocesses.
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
                try:
                    interruption.child_exit = child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                    interruption.child_exit = child.wait()
                raise interruption from error

    def base_options(self):
        # Match the 43M replay and numerical reference with TF32 disabled.
        return ["--device-type=cuda", "--training-mode=single", "--compute-dtype=bfloat16", "--attention-backend=sdpa",
                "--fp32-matmul-mode=strict",
                "--depth=8", "--aspect-ratio=64", "--head-dim=64", "--attention=mha", "--text-profile=plain",
                "--max-seq-len=1024", "--ffn-hidden-dim=1472", "--ffn-align=64",
                "--device-batch-size=4", "--total-batch-size=4096", "--independent-documents",
                "--track-packed-refs", "--reject-cross-split-duplicates", "--model-seed=42", "--data-shuffle-seed=42",
                "--warmup-steps=40", "--warmdown-ratio=.65", "--final-lr-frac=.05", "--eval-every=100",
                "--eval-tokens=16384", "--core-metric-every=-1", "--sample-every=-1", "--save-every-seconds=0",
                "--cuda-graph=off", "--compile-projection=off", "--compile-rmsnorm=off", "--tune-gemm=off",
                "--grouped-gemm=off", "--moe-fusion=off", "--fused-ce=off"]

    def execute(self, stage, dest, launch, inputs, *, restart):
        args = self.args

        def module(name, *params, **kwargs):
            return launch(["-m", name, *params], **kwargs)

        def probe(name, output, *params):
            module("scripts.final_single_gpu_acceptance", "_worker", name, output, *params)
            return output

        if stage == "environment":
            return [probe("environment", dest / "environment.json", args.device, args.expected_gpu or "")]
        if stage == "collect":
            output = module("pytest", "--collect-only", "-q")
            report = output.read_text(encoding="utf-8")
            match = re.search(r"(\d+) tests? collected", report)
            nodes = [line for line in report.splitlines() if re.match(r"^[^ :]+\.py::", line)]
            require(match and len(nodes) == int(match[1]) > 0 and len(nodes) == len(set(nodes)),
                    "Pytest did not report an exact list of collected node IDs")
            publish_json(dest / "collection.json", {"tests": int(match[1]), "nodeids": nodes})
            return [dest / "collection.json"]
        if stage == "data":
            module("data.cli", "verify", "--dataset-dir", args.dataset, "--reject-cross-split")
            output = dest / "data_validation.json"
            module("scripts.audit_lccc_derived", "--dataset-path", args.dataset, "--output", output)
            report = read_json(output)
            for split in ("train", "val", "test"):
                result = report["splits"][split]
                require(result["rows"] > 0 and not any(result[key] for key in (
                    "empty_text_rows", "whitespace_only_rows", "invalid_text_rows", "invalid_turn_rows",
                )), f"{split} failed accepted Parquet data checks")
            return [output]
        if stage == "tokenizer":
            output = probe("tokenizer", dest / "tokenizer_validation.json", args.tokenizer, args.expected_vocab)
            if args.qualification == "formal":
                module("scripts.tok_train", "--dataset-path", args.dataset, "--output-dir", args.tokenizer,
                       "--vocab-size", args.expected_vocab, "--max-chars", 50_000_000, "--doc-cap", 10_000,
                       "--seed", 42, "--verify-sampled-stream")
            return [output]
        if stage == "numerics":
            require(args.device == "cuda", "BF16 numerics requires CUDA")
            output = dest / "bf16_numerics.json"
            module("scripts.bench_bf16_gradient_reference", stdout=output)
            # dW accumulates identical quantized inputs in FP32. dX is also rounded to BF16.
            require_lm_head_reference(read_json(output))
            junit = dest / "bf16_tests.xml"
            autoregressive = "tests/test_autoregressive_numerics.py"
            targets = [
                "tests/test_cuda_sdpa_reference.py",
                f"{autoregressive}::test_variable_response_projection_preserves_dense_gradient",
                f"{autoregressive}::test_sparse_head_preserves_three_adamw_updates",
                f"{autoregressive}::test_decoder_first_update_and_adam_moments_match[sparse]",
                f"{autoregressive}::test_saturated_softcap_keeps_positive_loss",
                "tests/test_delta_chunk.py::test_cuda_bf16_chunk_against_fp32_scan",
                f"tests/test_sft_trajectory.py::{SFT_EPSILON_TEST}",
                "tests/test_text_training_reference.py",
                "tests/test_optimizer_numeric_audit.py",
                "tests/test_training_config.py::test_base_lr_reaches_final_fraction_at_horizon",
            ]
            module("pytest", "-q", "-o", "junit_family=legacy", "--junitxml", junit, *targets)
            counts = read_junit(junit, require_executed=True)
            scope = dest / "numerics_scope.json"
            publish_json(scope, {
                "scope": "plain_mha_base_numerical_gate",
                "cuda": ["Packed and continuous MHA/GQA SDPA vs independent FP32 attention",
                         "LM-head gradients against quantized and original FP32 inputs",
                         "BF16 cross-entropy and AdamW update comparisons among exact objective routes"],
                "host_references": ["Independent FP64 dense objective (RoPE, RMSNorm, SwiGLU, LM-head, cross-entropy)",
                                    "Muon and AdamW formula, state and replay checks",
                                    "Base schedule reaches the terminal multiplier"],
                "pytest": {"counts": counts, "targets": targets},
                "lm_head_quantized_fp32_relative_l2_upper_bound": LM_HEAD_FP32_BOUNDS,
            })
            return [output, junit, scope]
        if stage == "numerics-backends":
            require(args.device == "cuda", "BF16 backend numerics requires CUDA")
            junit = dest / "bf16_backend_tests.xml"
            targets = [
                "tests/test_delta_chunk.py::test_cuda_bf16_chunk_against_fp32_scan",
                "tests/test_qsa_triton.py::test_indexed_and_block_gradients_against_fp32",
                "tests/test_qsa_backends.py::test_full_qsa_model[False-bfloat16-compact-cuda]",
                "tests/test_qsa_backends.py::test_full_qsa_model[True-bfloat16-compact-cuda]",
                "tests/test_qsa_backends.py::test_full_qsa_model[False-bfloat16-triton]",
                "tests/test_qsa_backends.py::test_full_qsa_model[False-bfloat16-triton-blocks]",
            ]
            module("pytest", "-q", "-o", "junit_family=legacy", "--junitxml", junit, *targets)
            counts = read_junit(junit, require_executed=True)
            scope = dest / "numerics_scope.json"
            publish_json(scope, {
                "scope": "additional_single_device_cuda_backends",
                "cuda": ["Native GDN and KDA CUDA chunks vs FP32 scan", "QSA Triton vs explicit FP32 indexed attention",
                         "QSA Compact BF16 CUDA models in native and reference graph modes",
                         "QSA Triton compact and block BF16 models vs reference graph"],
                "pytest": {"counts": counts, "targets": targets},
                "remaining_backends": ["Optional FLA and FlashAttention packages require their own evidence"],
            })
            return [junit, scope]
        if stage == "regression":
            junit = dest / "regression.xml"
            extra_env = {}
            if args.excluded_tests:
                exclusions = read_json(args.excluded_tests)
                require(isinstance(exclusions, list), "Expected list of exact node IDs and exclusion reasons")
                previous = self.verify("collect")
                collected = read_json(self.attempt_path("collect", previous["attempt"]) / "collection.json")
                nodes = set(collected["nodeids"])
                for item in exclusions:
                    node = item["nodeid"]
                    require(node in nodes and item["reason"], "Each exclusion needs an exact collected node and reason")
                extra_env["NANOCHAT_ACCEPT_EXCLUDED_TESTS"] = str(args.excluded_tests)
            module("pytest", "-q", "--junitxml", junit, "-p", "scripts.final_single_gpu_acceptance", extra_env=extra_env)
            read_junit(junit)
            return [junit]
        if stage == "resume43":
            root = dest / "trajectory"
            module("scripts.accept_lccc_resume_43m", "--dataset-path", args.dataset,
                   "--tokenizer-dir", args.tokenizer, "--work", root, "--compat", "auto")
            result = read_json(root / "comparison.json")
            require(result["comparison_protocol"] == 3 and result["planned_updates"] == 100
                    and result["interruption_step"] == 50
                    and result["bitwise_equal"] is True and
                    {name: row["exit_code"] for name, row in result["runs"].items()} ==
                    {"full": 0, "crash": 75, "resume": 0}, "43M exact restart gate did not pass")
            artifacts = [root / filename for filename in ("comparison.json", *RESUME43_REPORTS, *RESUME43_METRICS.values())]
            artifacts.extend(
                root / f"{name}{suffix}" for name in ("full", "crash", "resume") for suffix in (".log", ".trace.jsonl"))
            for name in ("full", "crash", "resume"):
                source, = (row for row in jsonl(root / f"{name}.trace.jsonl") if row["event"] == "source")
                source_manifest = Path(source["manifest_path"]).resolve()
                require(source_manifest.is_relative_to(root), "43M process manifest escapes its attempt")
                artifacts.append(source_manifest)
            for label in ("full", "resumed"):
                _, files = checkpoint(root / label, result["model_tag"], 100, verify_files=False)
                artifacts.extend(files)
            interrupted = root / "resumed" / "base_checkpoints" / result["model_tag"]
            verified = probe("checkpoint", dest / "interrupted_checkpoint.json", interrupted, 50)
            artifacts.append(verified)
            for label in ("full", "resumed"):
                _, boundary_files = checkpoint(root / label, result["model_tag"], 50, final=False, verify_files=False)
                artifacts.extend(boundary_files)
            return artifacts
        if stage in ("base", "packing"):
            if stage == "base":
                return self.train_base(dest, "run", BASE_TAG, 1000, "obfd", inputs, module, probe, restart=restart)
            comparisons = {}
            artifacts = []
            for policy in ("fifo_bestfit", "obfd"):
                run = dest / policy
                artifacts.extend(self.train_base(dest, policy, f"pair-{policy}", 16, policy, inputs, module, probe))
                metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
                steady = metrics[3:]
                seconds = sum(row["step_seconds"] for row in steady)
                counters = read_json(run / "training_config.json")["loop_state"]["cumulative_data_metrics"]
                comparisons[policy] = {"measured_updates": len(steady), "nominal_tokens_per_second": 4096 * len(steady) / seconds,
                                       "valid_targets_per_second": sum(row["valid_targets"] for row in steady) / seconds,
                                       "cpu_step_seconds": seconds, "cuda_ms": sum(row["cuda_ms"] for row in steady),
                                       "fetch_ns": sum(row["fetch_ns"] for row in steady),
                                       "peak_allocated_bytes": max(row["peak_allocated"] for row in metrics),
                                       "peak_reserved_bytes": max(row["peak_reserved"] for row in metrics),
                                       "counters": counters}
            output = dest / "packing_comparison.json"
            publish_json(output, comparisons)
            return [*artifacts, output]
        if stage == "evaluate":
            prior = self.verify("base")
            root = self.attempt_path("base", prior["attempt"]) / "run"
            meta, _ = checkpoint(root, BASE_TAG, 1000, verify_files=False)
            files = []
            for split in ("val", "test"):
                output = dest / f"{split}_metrics.json"
                module("scripts.eval_base_split", "--checkpoint-root", root / "base_checkpoints", "--model-tag", BASE_TAG,
                       "--step", 1000, "--checkpoint-id", meta["checkpoint_id"],
                       "--dataset-path", args.dataset, "--split", split, "--device", args.device,
                       "--attention-backend", "sdpa", "--batch-size", 4, "--require-final", "--output", output)
                require_evaluation(read_json(output), meta, split, 1000)
                files.append(output)
            return files
        if stage == "long":
            files = []
            root = dest / "long"
            for length in LONG_LENGTHS:
                origin = ("--parquet", args.long_parquet) if args.long_parquet else ("--data", inputs["long_dataset"]["path"])
                params = [*origin, "--work", root, "--length", length,
                          "--steps", 3 if length == LONG_LENGTHS[-1] else 2, "--compare-resume"]
                module("scripts.accept_real_long_context", *params)
                case = root / str(length)
                result_path = case / "result.json"
                result = read_json(result_path)
                require(result["loader_version"] == 3 and result["packing_policy"] == "obfd_window_v1"
                        and result["coverage"]["longest_contiguous_supervised_tokens"] == length,
                        f"No verified OBFD contiguous targets at {length}")
                require(result["comparison"]["bitwise_equal"] is True
                        and len(result["updates"]) == (3 if length == LONG_LENGTHS[-1] else 2),
                        f"The long-context continuation gate did not pass at {length}")
                for job in result["jobs"].values():
                    log = Path(job["log"]).resolve()
                    require(log.is_relative_to(case) and file_record(log)["sha256"] == job["log_sha256"],
                            f"Original subprocess log changed at {length}")
                    files.append(log)
                files.append(result_path)
                files.extend(path for path in case.rglob("*") if path.is_file()
                             and any(part.endswith("_checkpoints") for part in path.parts))
            return files
        if stage == "retrieval":
            prior = self.verify("long")
            root = self.attempt_path("long", prior["attempt"]) / "long" / str(LONG_LENGTHS[-1])
            data = Path(inputs["long_dataset"]["path"])
            output = dest / "retrieval_results.jsonl"
            module("scripts.bench_data_context", *RETRIEVAL_LENGTHS, "--checkpoint-dir",
                   root / "full/base_checkpoints/long-context", "--checkpoint-step", 3, "--min-accuracy", .9,
                   "--background-parquet", data / "train/gutenberg-100.parquet",
                   "--held-out-parquet", data / "val/gutenberg-10.parquet",
                   "--memorize-work", dest / "retrieval-fixed", stdout=output)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            digest(rows)
            require([row["length"] for row in rows] == list(RETRIEVAL_LENGTHS)
                    and len({row["checkpoint_id"] for row in rows}) == 1
                    and all(row["passed"] is True and row["fixed_hits"] == row["held_out_hits"] == 3
                            and row["independent"]["accuracy"] >= .9 for row in rows),
                    "Retrieval length ladder did not pass for one frozen checkpoint")
            return [output]
        raise ValueError(f"Unknown stage: {stage}")

    def train_base(self, dest, name, tag, steps, policy, inputs, module, probe, *, restart=False):
        root = dest / name
        plan = {"protocol": PROTOCOL, "profile": self.args.qualification, "tag": tag,
                "planned_updates": steps, "packing": policy, "inputs": inputs,
                "user_plan": read_json(self.args.plan) if self.args.plan else None}
        if not restart:
            root.mkdir()
            shutil.copytree(self.args.tokenizer, root / "tokenizer")
            publish_json(root / "acceptance_plan.json", plan)
        else:
            require(read_json(root / "acceptance_plan.json") == plan, "Cannot resume a mutated training plan")
        require(inventory(root / "tokenizer", (".json", ".pt", ".txt", ".dict")) == inputs["tokenizer"]["files"],
                "Working tokenizer no longer matches the frozen snapshot")
        cmd = [*self.base_options(), "--dataset-path", self.args.dataset, "--num-iterations", steps,
               f"--packing-policy={policy}", "--tokenized-cache-dir", root / "token_cache",
               "--exposure-audit-dir", root / "exposure", f"--model-tag={tag}", "--save-every", 250]
        prior = None
        if restart:
            try:
                prior = checkpoint(root, tag, steps)
            except (OSError, KeyError, ValueError):
                cmd.append("--resume")
        if prior is None:
            module("scripts.base_train", *cmd, extra_env={
                "NANOCHAT_BASE_DIR": str(root), "NANOCHAT_STRICT_REPLAY": "1", "NANOCHAT_MEASURE_CUDA": "1",
                "NANOCHAT_ACCEPTANCE_UPDATE_PROBES": "1",
            })
            metadata, files = checkpoint(root, tag, steps, verify_files=False)
        else:
            metadata, files = prior
        result = probe("checkpoint", root / f"verified_{uuid4().hex}.json",
                       root / "base_checkpoints" / tag, steps)
        files.append(result)
        if tag == BASE_TAG:
            for step in (250, 500, 750):
                _, intermediate = checkpoint(root, tag, step, final=False, verify_files=False)
                files.extend(intermediate)
        rows, logs = updates(root, tag, steps)
        state = metadata["dataloader"]["states"][0]
        expected = "obfd_window_v1" if policy == "obfd" else "fifo_bestfit_v1"
        require(state["config"]["packing_algorithm"] == expected and (policy != "obfd" or state["version"] == 3),
                "Active DataLoader packing or state version differs from the plan")
        require(metadata["precision_policy"]["compute_dtype"] == "bfloat16"
                and metadata["training_policy"]["attention_backend"] == "sdpa"
                and metadata["training_policy"]["independent_documents"] is True
                and not any(row["compiled"] for row in rows), "Run did not use eager BF16 document-isolated SDPA")
        precision = metadata["precision_policy"]
        require(precision["fp32_matmul_mode"] == "strict" and precision["tf32_enabled"] is False,
                "Effective FP32 matmul mode differs from the acceptance plan")
        model = metadata["model_config"]
        expected = {"n_layer": 8, "n_embd": 512, "n_head": 8, "n_kv_head": 8, "sequence_len": 1024,
                    "ffn_hidden_dim": 1472, "text_profile": "plain", "vocab_size": self.args.expected_vocab}
        require(all(model[key] == value for key, value in expected.items()),
                "Effective model does not match the frozen plan")
        peaks = metadata["optimizer_group_initial_lrs"]
        require(len(peaks) == len(rows[-1]["learning_rates"]) and all(
            math.isclose(rate, .05 * peak, rel_tol=1e-10, abs_tol=1e-14)
            for rate, peak in zip(rows[-1]["learning_rates"], peaks, strict=True)
        ), "Live optimizer-group rates contradict the final update multiplier")
        require(all(finite_number(row["optimizer_stats"]["global_grad_norm"]) for row in rows),
                "Missing or nonfinite optimizer gradients")
        require(all(finite_number(row["smoothed_loss_per_target"]) and row["parameter_update_probe"]["all_finite"]
                    for row in rows), "Missing or nonfinite smoothed loss or sampled parameter update")
        require(any(group["update_norm"] > 0 for row in rows for group in row["parameter_update_probe"]["groups"]),
                "Sampled parameters did not update")
        config = root / "training_config.json"
        publish_json(config, metadata)
        metrics = root / ("metrics.jsonl" if not (root / "metrics.jsonl").exists() else f"metrics-{uuid4().hex}.jsonl")
        with metrics.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return [*files, *logs, root / "acceptance_plan.json", config, metrics]


@contextmanager
def work_lock(args):
    work = args.work
    paths = [item for item in (args.dataset, args.tokenizer, args.long_data, args.long_parquet) if item is not None]
    require(not ROOT.is_relative_to(work) and all(
        not (work.is_relative_to(item) or item.is_relative_to(work)) for item in paths),
        "Work directory overlaps checkout or inputs")
    require(not any(work.is_relative_to(Path("/hy-tmp") / path) for path in ("lccc-run1", "lccc-run2")),
            "Historical directories are read-only")
    marker = work / ".single_gpu_acceptance.json"
    if args.verify_existing:
        require(marker.is_file(), "No acceptance record in the selected work directory")
    else:
        work.mkdir(parents=True, exist_ok=True)
    lock = work / ".acceptance.lock"
    require(lock.resolve() == lock and marker.resolve() == marker, "Unsafe acceptance marker or lock")
    with lock.open("rb" if args.verify_existing else "a+b") as stream:
        fcntl.flock(stream, (fcntl.LOCK_SH if args.verify_existing else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        if not marker.exists():
            require(not any(path != lock for path in work.iterdir()),
                    "Use an empty work directory or an existing acceptance directory")
            publish_json(marker, {"protocol": PROTOCOL, "run_id": uuid4().hex}, exclusive=True)
        identity = read_json(marker)
        require(identity.get("protocol") == PROTOCOL and token_id(identity.get("run_id"), 32),
                "Unsupported acceptance work directory")
        yield identity["run_id"]


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable, help="Interpreter used for every training and verification subprocess")
    parser.add_argument("--dataset", type=Path, help="Admitted LCCC dataset root")
    parser.add_argument("--tokenizer", type=Path, help="Frozen tokenizer directory")
    parser.add_argument("--plan", type=Path, help="Additional frozen plan attached to acceptance evidence")
    parser.add_argument("--long-data", type=Path, help="Gutenberg root with separate train and val Parquet")
    parser.add_argument("--long-parquet", type=Path, help="Explicit Gutenberg train shard")
    parser.add_argument("--compat-dir", type=Path, default=ROOT / "scripts/cloud_torch24_compat")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cuda-visible-devices", default="0", help="Single CUDA device selector")
    parser.add_argument("--qualification", choices=("formal", "functional"), default="formal",
                        help="formal BASE requires the archived Run3 runtime, tokenizer and dataset inventory")
    parser.add_argument("--expected-gpu", help="Optional GPU name substring checked by environment stage")
    parser.add_argument("--expected-vocab", type=int, default=16384)
    parser.add_argument("--stage", required=True, action="append", choices=STAGE_DEPS)
    parser.add_argument("--excluded-tests", type=Path, help="JSON list of exact pytest node IDs with exclusion reasons")
    parser.add_argument("--continue-on-failure", action="store_true")
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--resume", action="store_true", help="Reuse verified outcomes and continue interrupted Base")
    reuse.add_argument("--verify-existing", action="store_true", help="Validate existing evidence without executing stages")
    args = parser.parse_args(argv)
    if args.expected_vocab < 1:
        parser.error("--expected-vocab must be positive")
    if len(args.stage) != len(set(args.stage)):
        parser.error("Select each stage once per invocation")
    for name in ("work", "dataset", "tokenizer", "plan", "long_data", "long_parquet", "compat_dir", "excluded_tests"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    executable = shutil.which(args.python)
    if not executable:
        parser.error(f"Python interpreter not found: {args.python}")
    args.python = str(Path(executable).absolute())
    return args


def run(args):
    with work_lock(args) as run_id:
        args.run_id = run_id
        state = source_state()
        evidence = args.work / "source_state.json"
        if evidence.exists() or args.verify_existing:
            require(read_json(evidence) == state, "Candidate source changed. Use a new work directory")
        else:
            publish_json(evidence, state)
        visible = args.cuda_visible_devices if args.device == "cuda" else ""
        env, runtime = discover(args.python, args.compat_dir, visible)
        runner = Runner(args, env, runtime, state)
        if not args.verify_existing:
            runner.stages.mkdir(exist_ok=True)
        require(runner.stages.resolve() == runner.stages and runner.stages.is_dir(), "Invalid evidence directory")
        batch = []
        batch_path = args.work / f"invocation-{uuid4().hex}.json"
        outcome = 0
        for stage in args.stage:
            print(f"[acceptance] {'verifying' if args.verify_existing else 'starting'} {stage}", flush=True)
            try:
                runner.run(stage)
            except (StageFailure, KeyboardInterrupt, OSError, ValueError, KeyError, TypeError, ElementTree.ParseError) as error:
                rc = getattr(error, "exit_code", 130 if isinstance(error, KeyboardInterrupt) else 1)
                print(f"[acceptance] {stage} failed ({rc}) {error}", file=sys.stderr, flush=True)
                batch.append({"stage": stage, "exit_code": rc, "error": str(error)})
                outcome = outcome or rc
                if not args.verify_existing:
                    publish_json(batch_path, batch)
                if isinstance(error, KeyboardInterrupt) or not args.continue_on_failure:
                    break
            else:
                batch.append({"stage": stage, "exit_code": 0})
                if not args.verify_existing:
                    publish_json(batch_path, batch)
        return outcome


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_worker":
        worker(argv[1:])
        return 0
    args = parse_args(argv)

    def terminate(signum, _frame):
        raise Interrupted(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        return run(args)
    except (StageFailure, KeyboardInterrupt, OSError, ValueError, KeyError, TypeError) as error:
        print(f"[acceptance] {error}", file=sys.stderr)
        return getattr(error, "exit_code", 130 if isinstance(error, KeyboardInterrupt) else 1)
    finally:
        signal.signal(signal.SIGTERM, previous)


def pytest_collection_modifyitems(config, items):
    """Exact node-ID deselection for the dedicated single-device regression stage."""
    path = os.getenv("NANOCHAT_ACCEPT_EXCLUDED_TESTS")
    if path:
        excluded = {item["nodeid"] for item in read_json(Path(path))}
        removed = [item for item in items if item.nodeid in excluded]
        require({item.nodeid for item in removed} == excluded, "Exclusion list differs from current pytest collection")
        items[:] = [item for item in items if item.nodeid not in excluded]
        config.hook.pytest_deselected(items=removed)


if __name__ == "__main__":
    raise SystemExit(main())
