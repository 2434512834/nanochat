"""Execute an offline, single-rank plan using repository entry points."""

import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

from nanochat.fingerprints import canonical_json_sha256, file_snapshot_identity
from nanochat.pipeline.config import MODULES, SOURCE_ROOT, external_path, output_path
from nanochat.pipeline.state import now


def provenance():
    source = {}
    for folder in ("data", "nanochat", "scripts", "tasks", "chat", "quantization"):
        for path in sorted((SOURCE_ROOT / folder).rglob("*.py")):
            source[path.relative_to(SOURCE_ROOT).as_posix()] = file_snapshot_identity(path)["sha256"]
    commit = None
    if (SOURCE_ROOT / ".git").exists():
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=SOURCE_ROOT,
                                capture_output=True, text=True, check=True)
        commit = result.stdout.strip()
    return {
        "source_commit": commit,
        "source_fingerprint": canonical_json_sha256(source),
        "environment_fingerprint": canonical_json_sha256({
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        }),
    }


def resolve_output(directory, relative):
    path = directory / output_path(relative)
    if path.resolve() != path:
        raise ValueError(f"artifact path uses a symbolic link: {path}")
    return path


def resolve_inputs(stage, prior):
    inputs = {}
    for role, spec in stage["inputs"].items():
        if isinstance(spec, str):
            producer, artifact = spec.split(".")
            verified = prior.get(producer)
            if verified is None:
                raise ValueError(f"upstream stage {producer} has no verified outputs")
            identity = verified[artifact]
            path = identity["path"]
        else:
            identity, path = spec, external_path(spec["path"])
        actual = file_snapshot_identity(path)
        if actual["sha256"] != identity["sha256"]:
            raise ValueError(f"artifact digest mismatch for role {role}: {path}")
        inputs[role] = actual
    return inputs


def command(stage, args, inputs, outputs, directory):
    substitutions = {f"@input:{role}": item["path"] for role, item in inputs.items()}
    substitutions.update({f"@input_dir:{role}": str(Path(item["path"]).parent)
                          for role, item in inputs.items()})
    substitutions.update({f"@output:{role}": str(path) for role, path in outputs.items()})
    substitutions.update({f"@output_dir:{role}": str(path.parent) for role, path in outputs.items()})
    substitutions["@work"] = str(directory / "work")
    return [sys.executable, "-m", MODULES[stage["type"]],
            *(substitutions.get(arg, arg) for arg in args)]


def child_environment(directory):
    keys = {"PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
            "PYTHONPATH", "OMP_NUM_THREADS"}
    return {key: os.environ[key] for key in keys if key in os.environ} | {
        "NANOCHAT_BASE_DIR": str(directory / "work"),
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1",
    }


def terminate(process):
    for signum, timeout in ((signal.SIGTERM, 10), (signal.SIGKILL, None)):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue


def run_child(argv, environment, log, lease_fd, store):
    with log.open("xb") as handle:
        with subprocess.Popen(argv, cwd=SOURCE_ROOT, env=environment, stdin=subprocess.DEVNULL,
                              stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                              pass_fds=(lease_fd,)) as process:
            try:
                while True:
                    try:
                        return process.wait(timeout=0.25), False
                    except subprocess.TimeoutExpired:
                        if store.cancelled():
                            return terminate(process), True
            except BaseException:
                terminate(process)
                raise


def execute(directory, store, lease_fd):
    snapshot = store.snapshot()
    prior = {}
    all_passed = True
    (directory / "logs").mkdir(exist_ok=True)
    (directory / "work").mkdir(exist_ok=True)
    for key in snapshot["order"]:
        stage = snapshot["config"]["stages"][key]
        record = snapshot["stages"][key]
        if store.cancelled():
            return 1
        try:
            inputs = resolve_inputs(stage, prior)
            outputs = {role: resolve_output(directory, path) for role, path in stage["outputs"].items()}
            if record["status"] == "SUCCEEDED":
                if inputs != record["detail"]["inputs"] or output_identities(stage, outputs) != record["detail"]["outputs"]:
                    raise ValueError(f"{key}: previously committed artifact identity changed")
                prior[key] = record["detail"]["outputs"]
                continue
            args = stage["args"]
            if record["attempt"] and "resume_args" in stage:
                previous = next(event for event in reversed(snapshot["events"])
                                if event["stage"] == key and event["status"] == "RUNNING")
                if inputs != previous["detail"]["inputs"]:
                    raise ValueError(f"{key}: native resume inputs differ from the recorded attempt")
                args = stage["resume_args"]
            elif record["attempt"] and (record["status"] == "RUNNING" or stage["type"] in {
                "tokenizer", "base", "mid", "sft", "dpo", "rm", "prm", "rlvr", "distill",
            }):
                raise ValueError(f"{key}: an attempted stage requires explicit native resume arguments")
            if any(path.exists() for path in outputs.values()):
                raise ValueError(f"{key}: uncommitted output exists; use a clean new run")
        except (OSError, RuntimeError, ValueError) as exc:
            if record["status"] == "SUCCEEDED":
                raise
            store.update(key, "BLOCKED", error=str(exc))
            all_passed = False
            continue

        log = directory / "logs" / f"{key}.{record['attempt'] + 1}.log"
        argv = command(stage, args, inputs, outputs, directory)
        detail = {"started": now(), "log": str(log), "inputs": inputs, "argv": argv}
        store.update(key, "RUNNING", **detail)
        start = time.monotonic()
        try:
            exit_code, cancelled = run_child(argv, child_environment(directory), log, lease_fd, store)
            detail.update(exit_code=exit_code, duration_seconds=time.monotonic() - start)
            if cancelled:
                store.update(key, "CANCELLED", **detail)
                return 1
            if exit_code:
                raise ValueError(f"stage exited with status {exit_code}")
            if resolve_inputs(stage, prior) != inputs:
                raise ValueError("input artifacts changed while the stage was running")
            verified = output_identities(stage, outputs)
        except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as exc:
            store.update(key, "FAILED", **detail, error=str(exc) or type(exc).__name__)
            if isinstance(exc, KeyboardInterrupt):
                raise
            all_passed = False
        else:
            prior[key] = verified
            store.update(key, "SUCCEEDED", **detail, outputs=verified)
    return 0 if all_passed else 1


def output_identities(stage, outputs):
    if stage["type"] == "native_export":
        from scripts.checkpoint.native_package import verify_inventory

        manifests = [path for path in outputs.values() if path.name == "manifest.json"]
        if len(manifests) != 1:
            raise ValueError("native export must register its package manifest")
        verify_inventory(manifests[0].parent)
    return {role: file_snapshot_identity(path) for role, path in outputs.items()}
