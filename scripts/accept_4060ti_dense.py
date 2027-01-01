"""Single-GPU Dense GPT acceptance using the repository's training entry points."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import yaml

from scripts.training_cycle import publish


def digest(path):
    with path.open("rb") as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
        return value.hexdigest()


INTERRUPT_AFTER_UPDATE = """
import os, runpy, signal, sys
from nanochat.run_identity import RunRecorder
original = RunRecorder.log
def log(self, event, *, step=None, **fields):
    original(self, event, step=step, **fields)
    if event == "update" and step == int(os.environ["NANOCHAT_ACCEPT_INTERRUPT"]):
        os.kill(os.getpid(), signal.SIGTERM)
RunRecorder.log = log
module = os.environ["NANOCHAT_ACCEPT_MODULE"]
sys.argv[0] = module
runpy.run_module(module, run_name="__main__")
"""

DETERMINISTIC_CUDA = """
import runpy, sys, torch
torch.use_deterministic_algorithms(True)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.compiler.set_stance("force_eager")
"""

INTERRUPT_NATIVE = """
import os, runpy, signal
import scripts.stage_train as stage
original = stage.save_checkpoint
def save(directory, step, *args, **kwargs):
    original(directory, step, *args, **kwargs)
    if str(step) == os.environ.get("NANOCHAT_ACCEPT_INTERRUPT"):
        os.kill(os.getpid(), signal.SIGTERM)
stage.save_checkpoint = save
runpy.run_module(os.environ["NANOCHAT_ACCEPT_MODULE"], run_name="__main__")
"""


class ReplayMismatch(ValueError):
    """Two completed CUDA trajectories differ at the required precision."""


def require_exact(left, right, location):
    import struct
    import torch

    if type(left) is type(right):
        if isinstance(left, torch.Tensor):
            if left.dtype == right.dtype and left.shape == right.shape and torch.equal(
                left.reshape(-1).contiguous().view(torch.uint8),
                right.reshape(-1).contiguous().view(torch.uint8),
            ):
                return
        elif isinstance(left, dict) and left.keys() == right.keys():
            for key in left:
                require_exact(left[key], right[key], f"{location}.{key}")
            return
        elif isinstance(left, (tuple, list)) and len(left) == len(right):
            for index, (a, b) in enumerate(zip(left, right)):
                require_exact(a, b, f"{location}[{index}]")
            return
        elif isinstance(left, float):
            if struct.pack("!d", left) == struct.pack("!d", right):
                return
        elif not isinstance(left, (dict, tuple, list)) and left == right:
            return
    raise ReplayMismatch(f"Bitwise continuation mismatch at {location}")


def compare_updates(left, right, count, keys):
    def updates(directory):
        rows = {}
        for path in directory.glob("run_records/*/*/events.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["event"] == "update":
                    step = row["step"]
                    if step in rows or row["valid_targets"] <= 0:
                        raise ValueError(f"Duplicate or unsupervised update at {directory} step {step}")
                    rows[step] = {key: row[key] for key in keys}
        if set(rows) != set(range(1, count + 1)):
            raise ValueError(f"Unexpected update trajectory at {directory}")
        return rows

    reference, resumed = updates(left), updates(right)
    require_exact(reference, resumed, "committed update trajectory")
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training/4060ti_dense.yaml"))
    parser.add_argument("--cycle", type=Path, default=Path("configs/training/4060ti_dense_cycle.json"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--smoke-lccc", type=Path,
                        help="Use an existing isolated LCCC subset and label evidence as a smoke run")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.root / ".acceptance.lock"), timeout=0):
        run(args)


def run(args):
    import torch
    import pyarrow.parquet as pq

    from nanochat.checkpoint_manager import (CHECKPOINT_FAMILIES, _verify_candidate_checkpoint,
                                             load_checkpoint_with_tokenizer, tokenizer_sha256)
    from nanochat.training_config import head_layout
    from scripts.mid_train import ORDER

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cycle = json.loads(args.cycle.read_bytes())
    for name in ("base_steps", "sft_steps", "post_steps"):
        if type(cycle[name]) is not int or cycle[name] < 2:
            raise ValueError(f"{name} must leave at least one update on either side of interruption")
    root = args.root.resolve()
    status_path = root / "status.json"
    if status_path.exists():
        raise ValueError("Use a fresh acceptance directory")
    stages = ["preflight", "tokenizer", "base", "base_resume", "base_inference", *ORDER, "sft", "sft_resume",
              "distill", "dpo", "rlvr", "joint", "agent", "final"]
    status = {name: {"status": "NOT_RUN"} for name in stages}
    env = dict(os.environ, NANOCHAT_BASE_DIR=str(root), PYTHONUNBUFFERED="1", NANOCHAT_MEASURE_CUDA="1",
               NANOCHAT_AUDIT_TENSORS="1")
    for name in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
        if int(env.get(name, 0 if name != "WORLD_SIZE" else 1)) != (1 if name == "WORLD_SIZE" else 0):
            raise ValueError("This acceptance requires one process")

    def record(name, state, **evidence):
        status[name] = dict(status=state, **evidence)
        publish(status_path, status)

    def call(name, module, options, *, overrides=None, hook=None, expected_exit=0):
        if module == "scripts.chat_sft":
            hook = DETERMINISTIC_CUDA + (hook or f"runpy.run_module({module!r}, run_name='__main__')")
            overrides = {**(overrides or {}), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        entry = ["-m", module] if hook is None else ["-c", hook]
        command = [sys.executable, *entry, *map(str, options)]
        with (root / f"{name}.log").open("x", encoding="utf-8") as stream:
            print(json.dumps(command, ensure_ascii=False), file=stream, flush=True)
            child_env = {**env, "NANOCHAT_ACCEPT_MODULE": module, **(overrides or {})}
            if module in ("data.cli", "scripts.tok_train"):
                result = subprocess.run(command, env=child_env, stdout=stream, stderr=subprocess.STDOUT)
            else:
                result = measured_run(name, command, child_env, stream)
        if result.returncode != expected_exit:
            raise ValueError(f"{module} returned {result.returncode}, expected {expected_exit}. See {name}.log.")

    def measured_run(name, command, child_env, stream):
        path = root / f"{name}.gpu.csv"
        monitor_args = ["nvidia-smi", f"--id={env.get('CUDA_VISIBLE_DEVICES', '0')}",
                        "--query-gpu=timestamp,memory.used,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits", "-lms", "250"]
        with path.open("x", encoding="utf-8") as samples:
            writer = csv.writer(samples)
            writer.writerow(["timestamp", "used_mib", "free_mib", "utilization_percent"])
            samples.flush()
            monitor = subprocess.Popen(monitor_args, stdout=samples, stderr=stream)
            try:
                result = subprocess.run(command, env=child_env, stdout=stream, stderr=subprocess.STDOUT)
            finally:
                monitor.terminate()
                monitor.wait()
        with path.open(encoding="utf-8") as samples:
            free = [int(row["free_mib"]) for row in csv.DictReader(samples) if row["free_mib"].strip().isdigit()]
        if not free or min(free) < config["runtime"]["reserve_mib"]:
            raise ValueError(f"VRAM reserve gate failed. See {path.name}.")
        return result

    def attempt(name, action):
        try:
            outcome = action()
            record(name, outcome.pop("status"), **outcome)
            return True
        except Exception as error:
            record(name, "FAIL", reason=str(error))
            return False

    model = config["model"]
    runtime = config["runtime"]
    context = model["context"]
    backend = f"--attention-backend={model['attention_backend']}"
    inference_backend = [backend]
    if model["attention_backend"] == "sdpa" and "inference_sdpa_kernel" in runtime:
        inference_backend.append(f"--sdpa-kernel={runtime['inference_sdpa_kernel']}")
    dtype = f"--compute-dtype={runtime['compute_dtype']}"
    tag = "4060ti-dense"
    batch = [f"--device-batch-size={runtime['device_batch_size']}", f"--total-batch-size={context}",
             f"--max-seq-len={context}", "--eval-every=2", f"--eval-tokens={2 * context}"]
    data = Path(config["data"]["parquet_output_dir"]).resolve() / "lccc_base"
    if args.smoke_lccc:
        data = args.smoke_lccc.resolve()

    def preflight():
        from data.parquet.quality import remaining_cross_split_count
        from nanochat.flash_attention import preflight_attention_backend, resolve_attention_backend

        if torch.cuda.device_count() != runtime["world_size"] or not torch.cuda.is_bf16_supported():
            raise RuntimeError("One BF16 CUDA device is required")
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        if "RTX 4060 Ti" not in props.name or total < 15 * 1024**3:
            raise RuntimeError(f"Unexpected device {props.name} with {total} bytes")
        if free < runtime["reserve_mib"] * 1024**2:
            raise RuntimeError(f"Insufficient free VRAM: {free} bytes")
        width, query, kv = head_layout(model["depth"], model["aspect_ratio"], model["head_dim"],
                                       int(model["attention"].removeprefix("gqa-")))
        device = torch.device("cuda")
        selected = resolve_attention_backend(
            device, torch.bfloat16, model["head_dim"], requested=model["attention_backend"])
        if selected.name != model["attention_backend"]:
            raise RuntimeError(f"Unexpected attention backend {selected}")
        attention_report = {}
        preflight_attention_backend(selected, device, torch.bfloat16, model["head_dim"], query, kv,
                                    [(-1, 0)], batch_size=1, sequence_len=context,
                                    report=attention_report)
        torch.cuda.empty_cache()
        manifest = data / "manifest.json"
        metadata = json.loads(manifest.read_bytes())
        source = Path(metadata["source"]).resolve()
        if not args.smoke_lccc and source != Path(config["data"]["source_dir"]).resolve():
            raise ValueError("Converted LCCC-BASE source differs from configuration")
        exact = metadata.get("quality_report", {}).get("exact_duplicates", {})
        if (exact.get("policy") != metadata.get("duplicate_policy")
                or not exact.get("session_isolation") or remaining_cross_split_count(exact) != 0):
            raise ValueError("LCCC-BASE requires verified session isolation and zero exact cross-split duplicates")
        files = {"manifest.json": digest(manifest)}
        sources = {}
        for entry in metadata["files"]:
            filename = entry["source_file"]
            if Path(filename).name != filename:
                raise ValueError(f"Invalid LCCC source file name {filename}")
            actual = digest(source / filename)
            if actual != entry["source_sha256"]:
                raise ValueError(f"LCCC source bytes changed: {filename}")
            sources[filename] = actual
        counts = {}
        for split in ("train", "val", "test"):
            entry = metadata["splits"][split]
            shards = sorted((data / split).glob("*.parquet"))
            if not shards or [p.relative_to(data).as_posix() for p in shards] != sorted(entry["shards"]):
                raise ValueError(f"Unexpected {split} shards")
            rows = 0
            for path in shards:
                with pq.ParquetFile(path) as parquet:
                    if not {"text", "turns"}.issubset(parquet.schema_arrow.names):
                        raise ValueError(f"Missing text or turns in {path}")
                    rows += parquet.metadata.num_rows
                files[path.relative_to(data).as_posix()] = digest(path)
            if rows != entry["rows"]:
                raise ValueError(f"Unexpected {split} row count")
            counts[split] = rows
        env["NANOCHAT_DATASET_SHA256"] = hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest()
        return dict(status="PASS", smoke=bool(args.smoke_lccc), gpu=props.name,
                    cuda=torch.version.cuda, torch=torch.__version__,
                    free_bytes=free, total_bytes=total, backend=selected.name, attention=attention_report, width=width,
                    heads=query, kv_heads=kv, dataset_sha256=env["NANOCHAT_DATASET_SHA256"],
                    files=files, source_files=sources, row_counts=counts)

    if not (data / "manifest.json").is_file():
        if args.smoke_lccc:
            record("preflight", "BLOCKED", reason=f"Missing LCCC-BASE subset at {data}")
            return
        source = Path(config["data"]["source_dir"])
        if not source.is_dir():
            record("preflight", "BLOCKED", reason=f"Missing LCCC-BASE source at {source}")
            return
        try:
            call("convert", "data.cli", ["convert", "--dataset-path", source, "--output-dir",
                 data.parent, "--workers=3", "--preserve-turns", "--session-isolation"])
        except ValueError as error:
            record("preflight", "FAIL", reason=str(error))
            raise SystemExit(1) from error
    if not attempt("preflight", preflight):
        raise SystemExit("GPU or data preflight failed. See status.json.")

    def tokenizer():
        from nanochat.tokenizer import get_tokenizer, native_tokenizer_mode, tokenizer_artifact_info
        from nanochat.tokenizer_config import TokenizerTrainingConfig

        policy = TokenizerTrainingConfig.from_mapping(config["tokenizer"])
        directory = root / "tokenizer"
        call("tokenizer", "scripts.tok_train", ["--dataset-path", data, "--config", args.config.resolve(),
                                               "--output-dir", directory])
        first = get_tokenizer(directory)
        sha = tokenizer_sha256(first)
        second = get_tokenizer(directory, expected_sha256=sha)
        prompts = ["你好，今天怎么样？", "LCCC-BASE", "123"]
        if (first.get_vocab_size() != policy.vocab_size
                or native_tokenizer_mode(first.pretokenizer) != policy.mode
                or first.encode(prompts) != second.encode(prompts)):
            raise ValueError("Tokenizer vocabulary or reload mismatch")
        env.update(NANOCHAT_TOKENIZER_DIR=str(directory), NANOCHAT_TOKENIZER_SHA256=sha)
        return dict(status="PASS", vocabulary=first.get_vocab_size(), sha256=sha,
                    tokenizer=tokenizer_artifact_info(first),
                    files={name: digest(directory / name) for name in ("tokenizer.json", "token_bytes.pt")})

    if not attempt("tokenizer", tokenizer):
        raise SystemExit("Tokenizer validation failed. See status.json.")

    def train(name, module, options, directory, step):
        call(name, module, options)
        meta = _verify_candidate_checkpoint(directory, step, purpose="model")
        return dict(status="BLOCKED", updates=step, checkpoint_id=meta["checkpoint_id"],
                    model_config=meta["model_config"], directory=str(directory),
                    reason="Training and checkpoint verified. Exact continuation gate pending.")

    base = root / CHECKPOINT_FAMILIES["base"] / tag
    steps = cycle["base_steps"]
    base_model = dict(model)
    del base_model["attention_backend"], base_model["context"]
    model_args = [f"--{name.replace('_', '-')}={value}" for name, value in base_model.items()]
    common = ["--device-type=cuda", backend, dtype, "--cuda-graph=off", f"--model-tag={tag}"]
    base_args = [*common, *batch, *model_args, f"--num-iterations={steps}", "--save-every=1",
                 "--core-metric-every=-1", "--sample-every=-1", "--warmup-steps=2",
                 "--compile-projection=off", "--compile-rmsnorm=off", "--fused-ce=off",
                 "--track-packed-refs",
                 "--dataset-path", data, "--reject-cross-split-duplicates"]
    env["NANOCHAT_STRICT_REPLAY"] = "1"
    if not attempt("base", lambda: train("base", "scripts.base_train", base_args, base, steps)):
        raise SystemExit("BASE failed. See base.log and status.json.")

    def base_resume():
        from shutil import copytree
        split_root = root / "interrupted_base"
        copytree(root / "tokenizer", split_root / "tokenizer")
        split = split_root / CHECKPOINT_FAMILIES["base"] / tag
        cut = steps // 2
        overrides = {"NANOCHAT_BASE_DIR": str(split_root), "NANOCHAT_ACCEPT_INTERRUPT": str(cut)}
        call("base_interrupt", "scripts.base_train", base_args, overrides=overrides, hook=INTERRUPT_AFTER_UPDATE)
        _verify_candidate_checkpoint(split, cut, purpose="model")
        call("base_resume", "scripts.base_train", [*base_args, f"--resume-from-step={cut}"],
             overrides=overrides)
        previous = None
        for step in range(steps + 1):
            reference, resumed = [load_checkpoint_with_tokenizer(
                path, step, torch.device("cpu"), load_optimizer=True
            ) for path in (base, split)]
            require_exact(reference[:2], resumed[:2], f"step {step} model and optimizer")
            model_state, _, meta, tokenizer = reference
            for key in ("step", "training_schedule", "dataloader", "model_config",
                        "validation_data_fingerprint", "tokenizer"):
                require_exact(meta[key], resumed[2][key], f"step {step} {key}")
            for key in ("smooth_train_loss", "torch_rng_states", "cumulative_data_metrics"):
                require_exact(meta["loop_state"][key], resumed[2]["loop_state"][key], f"step {step} {key}")
            require_exact(tokenizer_sha256(tokenizer), tokenizer_sha256(resumed[3]), "tokenizer SHA256")
            if previous is not None and all(torch.equal(value, previous[name])
                                            for name, value in model_state.items()):
                raise ValueError(f"No parameter update at step {step}")
            previous = model_state
        require_exact(meta["val_bpb"], resumed[2]["val_bpb"], "final validation BPB")
        trajectory = compare_updates(base, split, steps, ("loss_nats_sum", "valid_targets",
                                     "learning_rates", "grad_sha256", "weights_sha256"))
        return dict(status="PASS", interrupted_step=cut, final_step=steps,
                    validation_bpb=meta["val_bpb"], comparison="bitwise", trajectory=trajectory)

    resumed = attempt("base_resume", base_resume)
    env.pop("NANOCHAT_STRICT_REPLAY")
    generated = attempt("base_inference", lambda: inference(call, "base_inference",
        ["--device-type=cuda", *inference_backend, f"--model-tag={tag}", "--source=base", f"--step={steps}"]))
    status["base"]["status"] = "PASS" if resumed and generated else "FAIL"
    status["base"]["reason"] = "See base_resume and base_inference."
    publish(status_path, status)
    parent_dir, parent_step, parent_family = base, steps, "base"
    recipe = Path(cycle["mid_recipe"])
    if recipe.is_file():
        mid_root = root / CHECKPOINT_FAMILIES["cpt"]
        plan = json.loads(recipe.read_bytes())
        plan.update(source=dict(dir=str(base), step=steps), run_dir=str(mid_root), processes=1,
                    runtime_args=["--device=cuda", dtype, backend, "--cuda-graph=off", "--save-every=1"])
        for stage in plan["stages"]:
            stage["steps"] = cycle["post_steps"]
            stage["context"] = min(stage["context"], context)
        mid_plan = root / "mid.json"
        publish(mid_plan, plan)
        try:
            call("mid", "scripts.mid_train", [mid_plan, "--execute"])
        except ValueError as error:
            print(f"MID stopped: {error}", file=sys.stderr)
        pointer = mid_root / "promoted.json"
        if pointer.is_file():
            promoted = json.loads(pointer.read_bytes())
            if promoted.get("name") in ORDER:
                parent_dir, parent_step, parent_family = Path(promoted["dir"]), promoted["step"], "cpt"
        from scripts.stage_pipeline import read_manifest

        pipeline = mid_root / "pipeline.json"
        native_source, native_stages = read_manifest(pipeline) if pipeline.is_file() else (None, [])
        native_by_name = {stage["name"]: stage for stage in native_stages}
        for name in ORDER:
            directory = mid_root / name
            last = directory / f"meta_{cycle['post_steps']:06d}.json"
            if last.is_file():
                metadata = _verify_candidate_checkpoint(directory, cycle["post_steps"], purpose="model")
                accepted = parent_dir.name in ORDER and ORDER.index(name) <= ORDER.index(parent_dir.name)
                record(name, "BLOCKED" if accepted else "FAIL", updates=cycle["post_steps"],
                       checkpoint_id=metadata["checkpoint_id"], evaluation=metadata["stage_training"]["after"],
                       reason="Exact continuation gate pending" if accepted else "Stage promotion failed")
                if accepted:
                    result = attempt(f"{name}_resume", lambda: verify_native_replay(
                        call, root, native_source, native_by_name[name], load_checkpoint_with_tokenizer,
                        torch.device("cpu")
                    ))
                    status[name].update(status="PASS" if result else "FAIL", reason=f"See {name}_resume.")
                    publish(status_path, status)
                    native_source = dict(dir=str(directory), step=cycle["post_steps"])
            else:
                record(name, "BLOCKED", reason="MID data admission or upstream promotion unavailable")
    else:
        for name in ORDER:
            record(name, "BLOCKED", reason=f"Missing MID recipe {recipe}")
    for name in ["sft", "distill", "dpo", "rlvr", "joint", "agent"]:
        if name == "sft":
            count = cycle["sft_steps"]
            output = root / CHECKPOINT_FAMILIES["sft"] / tag
            options = [*common, *batch, f"--num-iterations={count}", "--save-every=1",
                       "--chatcore-every=-1", f"--sft-test-tokens={2 * context}",
                       "--sft-dataset-path", data, "--reject-cross-split-duplicates",
                       f"--init-source={parent_family}", f"--init-model-tag={parent_dir.name}",
                       f"--model-step={parent_step}", "--load-optimizer=0"]
            if not attempt(name, lambda: train(name, "scripts.chat_sft", options, output, count)):
                for dependent in ("distill", "dpo", "rlvr", "joint", "agent"):
                    record(dependent, "BLOCKED", reason="SFT parent unavailable")
                break
            original_parent = _verify_candidate_checkpoint(parent_dir, parent_step, purpose="model")
            sft_meta = _verify_candidate_checkpoint(output, count, purpose="model")
            if sft_meta["sft_parent_id"] != original_parent["checkpoint_id"]:
                record(name, "FAIL", reason="SFT parent checkpoint ID mismatch")
                break
            if attempt("sft_resume", lambda: resume_sft(
                call, root, options, output, count, parent_dir, parent_family,
                load_checkpoint_with_tokenizer, torch.device("cpu")
            )):
                status[name]["status"] = "PASS"
                status[name]["reason"] = "See sft_resume and latest_inference."
            else:
                status[name]["status"] = "FAIL"
                status[name]["reason"] = "See sft_resume."
            publish(status_path, status)
            parent_dir, parent_step, parent_family = output, count, "sft"
            continue
        stage = cycle["post"][name]
        if stage is None:
            record(name, "BLOCKED", reason="No qualified stage-specific train and validation data configured")
            continue
        required = [Path(option.split("=", 1)[1]) for option in stage["args"]
                    if option.startswith(("--train=", "--validation="))]
        if "teacher_pack" in stage:
            required.append(Path(stage["teacher_pack"]) / "manifest.json")
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            record(name, "BLOCKED", reason="Missing stage inputs", missing=missing)
            continue
        mode = "rlvr" if name in ("joint", "agent") else name
        count = cycle["post_steps"]
        output = root / CHECKPOINT_FAMILIES[mode] / name
        manifest = root / f"{name}.json"
        publish(manifest, dict(version=1, profile="formal",
            source=dict(dir=str(parent_dir), step=parent_step),
            stages=[dict(name=name, mode=name,
                         output_dir=str(output), steps=count, processes=1,
                         args=[*stage["args"], "--device=cuda", dtype, backend, "--cuda-graph=off",
                               "--save-every=1", f"--max-seq-len={context}"], gates=stage["gates"])]))

        def train_post():
            if "teacher_pack" in stage:
                from scripts.qwen4_teacher import check_pack

                check_pack(Path(stage["teacher_pack"]))
            call(name, "scripts.stage_pipeline", [manifest])
            meta = _verify_candidate_checkpoint(output, count, purpose="model")
            return dict(status="BLOCKED", updates=count, checkpoint_id=meta["checkpoint_id"],
                        reason="Pipeline completed. Exact continuation gate pending.")

        if attempt(name, train_post):
            from scripts.stage_pipeline import read_manifest

            native_source, (native_stage,) = read_manifest(manifest)
            result = attempt(f"{name}_resume", lambda: verify_native_replay(
                call, root, native_source, native_stage, load_checkpoint_with_tokenizer, torch.device("cpu")
            ))
            status[name].update(status="PASS" if result else "FAIL", reason=f"See {name}_resume.")
            publish(status_path, status)
            parent_dir, parent_step, parent_family = output, count, mode
    latest = attempt("latest_inference", lambda: inference(call, "latest_inference",
        ["--device-type=cuda", *inference_backend, f"--model-tag={parent_dir.name}",
         f"--source={parent_family}", f"--step={parent_step}"]))
    def final_evaluation():
        suite = cycle["final_evaluation"]
        report = root / "final_evaluation.json"
        call("final_evaluation", "eval.fixed_eval", [
            "--device-type=cuda", backend, "--checkpoint-dir", parent_dir,
            "--step", parent_step, "--suite", suite["suite"], "--suite-sha256", suite["sha256"],
            "--max-new-tokens=64", "--tools=off", "--output", report,
        ])
        return dict(status="PASS", report=str(report))

    evaluated = attempt("final_evaluation", final_evaluation)
    unfinished = [name for name in stages if name != "final" and status[name]["status"] != "PASS"]
    record("final", "PASS" if latest and evaluated and not unfinished else "BLOCKED",
           latest_inference=latest, final_evaluation=evaluated, incomplete_stages=unfinished)
    if unfinished or not latest or not evaluated:
        raise SystemExit(2)


def inference(call, name, options):
    call(name, "scripts.chat_cli", [*options, "--prompt=你好", "--max-new-tokens=16"])
    return dict(status="PASS", log=f"{name}.log")


def resume_sft(call, root, options, output, count, parent, family, load, device):
    from shutil import copytree
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
    from scripts.training_cycle import sft_evaluation_complete

    branch = root / "interrupted_sft"
    copytree(root / "tokenizer", branch / "tokenizer")
    copytree(parent, branch / CHECKPOINT_FAMILIES[family] / parent.name)
    directory = branch / CHECKPOINT_FAMILIES["sft"] / output.name
    cut = count // 2
    overrides = {"NANOCHAT_BASE_DIR": str(branch), "NANOCHAT_ACCEPT_INTERRUPT": str(cut)}
    call("sft_interrupt", "scripts.chat_sft", options, overrides=overrides, hook=INTERRUPT_AFTER_UPDATE)
    resume_options = [option for option in options
                      if not str(option).startswith(("--model-step=", "--init-model-tag=", "--init-source="))]
    call("sft_resume", "scripts.chat_sft", [*resume_options, f"--resume-step={cut}"], overrides=overrides)
    if not all(sft_evaluation_complete(path, count) for path in (output, directory)):
        raise ValueError("Missing accepted terminal SFT evaluation")
    for step in range(1, count + 1):
        left, right = [load(path, step, device, load_optimizer=True) for path in (output, directory)]
        require_exact(left[:2], right[:2], f"SFT step {step} model and optimizer")
        for key in ("step", "model_config", "tokenizer", "sft_parent_id", "sft_coverage"):
            require_exact(left[2][key], right[2][key], f"SFT step {step} {key}")
        for key in ("rank_states", "data_fingerprint", "config", "optimizer_groups",
                    "smooth_train_loss", "objective_ema_state"):
            require_exact(left[2]["sft_resume"][key], right[2]["sft_resume"][key], f"SFT step {step} {key}")
    trajectory = compare_updates(output, directory, count, ("loss_nats_sum", "valid_targets",
                                                           "lr_progress", "learning_rates"))
    reports = [json.loads((path / f"sft_eval_{count:06d}.json").read_bytes()) for path in (output, directory)]
    for key in ("step", "evaluation_data_fingerprint", "validation", "test"):
        require_exact(reports[0][key], reports[1][key], f"SFT terminal evaluation {key}")
    return dict(status="PASS", interrupted_step=cut, final_step=count,
                validation_bpb=reports[0]["validation"]["bpb"], comparison="bitwise", trajectory=trajectory)


def verify_native_replay(call, root, source, stage, load, device):
    try:
        return resume_native(call, root, source, stage, load, device)
    except ReplayMismatch as error:
        result = resume_native(call, root, source, stage, load, device, strict=True)
        return {**result, "ordinary_replay_mismatch": str(error)}


def resume_native(call, root, source, stage, load, device, *, strict=False):
    import torch

    from scripts.stage_pipeline import ENTRY_POINTS

    name, mode, count = stage["name"], stage["mode"], stage["steps"]
    label = f"{name}_strict" if strict else name
    directory = root / "interrupted_native" / label
    reference = Path(stage["output_dir"])
    module = f"scripts.{ENTRY_POINTS[mode]}"
    cut = count // 2
    common = ["--source-dir", source["dir"], "--source-step", source["step"],
              "--steps", count, *stage["args"]]
    hook = INTERRUPT_NATIVE
    overrides = {}
    if strict:
        hook = DETERMINISTIC_CUDA + hook
        overrides["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        reference = root / "continuous_native" / label
        call(f"{label}_continuous", module, [*common, "--output-dir", reference],
             hook=hook, overrides=overrides)
    options = [*common, "--output-dir", directory]
    call(f"{label}_interrupt", module, options, hook=hook,
         overrides={**overrides, "NANOCHAT_ACCEPT_INTERRUPT": str(cut)}, expected_exit=130)
    resume = [f"--resume-step={cut}"]
    if mode == "dpo":
        meta = json.loads((directory / f"meta_{cut:06d}.json").read_bytes())
        resume.extend(["--resume", f"--run-id={meta['run_identity']['run_id']}"])
    call(f"{label}_resume", module, [*options, *resume],
         hook=hook if strict else None, overrides=overrides)
    previous, *_ = load(Path(source["dir"]), source["step"], device)
    for step in range(1, count + 1):
        left, right = [load(path, step, device, load_optimizer=True)
                       for path in (reference, directory)]
        require_exact(left[:2], right[:2], f"{name} step {step} model and optimizer")
        for key in ("step", "model_config", "tokenizer"):
            require_exact(left[2][key], right[2][key], f"{name} step {step} {key}")
        for key in ("source", "inputs", "before", "after"):
            require_exact(left[2]["stage_training"][key], right[2]["stage_training"][key], f"{name} {key}")
        if all(key in previous and torch.equal(value, previous[key]) for key, value in left[0].items()):
            raise ValueError(f"No parameter update in {name} step {step}")
        previous = left[0]
    return dict(status="PASS", interrupted_step=cut, final_step=count, deterministic=strict,
                evaluation=left[2]["stage_training"]["after"], comparison="bitwise")


if __name__ == "__main__":
    main()
