"""Local run identity, source snapshots, and structured training events.

Only source files from the explicit package allowlist enter a snapshot. Dataset
files, checkpoints, caches, and environment files are not scanned.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import socket
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist


SOURCE_DIRS = ("eval", "nanochat", "scripts", "experiments/arithmetic", "tasks", "data/parquet",
               "data/data_auditor/data_reader", "data/zh_skills", "data/agent_zh")
SOURCE_SUFFIXES = {".py"}
SOURCE_ROOT_FILES = ("pyproject.toml",)
SOURCE_ADDITIONAL_FILES = (
    "experiments/arithmetic/profiles.json",
    "data/cli.py", "data/dataset_reader.py", "data/document_identity.py", "data/verifiable_tasks.py",
    "configs/training/4060.yaml", "configs/training/minimind_64m.json", "configs/training/minimind_zero_64m.json",
    "data/reasoning_corpus.py", "configs/training/reasoning_smoke.yaml", "configs/training/reasoning_pilot.yaml",
)
ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES", "NANOCHAT_TRAIN_DTYPE", "NANOCHAT_RUN_ID", "NANOCHAT_TRAIN_ATTENTION_BACKEND",
    "NANOCHAT_OFFLINE", "HF_HUB_OFFLINE", "WANDB_MODE",
)
ACTUAL_CONFIG_KEYS = (
    "device_type", "world_size", "device_batch_size", "total_batch_size",
    "max_seq_len", "compute_dtype", "fp8", "fp8_recipe", "attention_backend",
    "attention_preflight",
    "num_iterations", "train_context_len", "model_tag", "gradient_clip_norm", "flops_estimate", "planned_flops",
    "audit_logp", "audit_logp_update", "audit_trajectories", "policy_probe_every",
    "rollout_temperature", "rollout_top_k", "rollout_max_new_tokens", "rollout_tools",
    "eval_temperature", "eval_top_k", "eval_max_new_tokens", "eval_tools", "eval_seed",
    "sample_qsa_paged_cache", "chatcore_qsa_paged_cache", "rollout_qsa_paged_cache", "eval_qsa_paged_cache",
    "validation_partition", "model_seed", "sft_shuffle_seed",
    "model_config", "model_parameters", "matrix_optimizer", "experiment_name", "sft_parent", "sft_eval_protocol",
    "sft_qualification",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _source_files(root: Path) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for directory_name in SOURCE_DIRS:
        directory = root / directory_name
        if not directory.is_dir() or directory.is_symlink():
            continue
        for path in directory.rglob("*"):
            if path.suffix not in SOURCE_SUFFIXES or not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(root)
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            files.append((relative.as_posix(), path))
    for name in SOURCE_ROOT_FILES:
        path = root / name
        if path.is_file() and not path.is_symlink():
            files.append((name, path))
    for name in SOURCE_ADDITIONAL_FILES:
        path = root / name
        if path.is_file() and not path.is_symlink():
            files.append((name, path))
    return sorted(files)


def source_fingerprint(root: str | Path) -> dict:
    """Hash the exact allowlisted source bytes and their relative paths."""
    root = Path(root).resolve()
    digest = hashlib.sha256()
    entries = []
    for relative, path in _source_files(root):
        data = path.read_bytes()
        file_digest = hashlib.sha256(data).hexdigest()
        encoded_name = relative.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(4, "big"))
        digest.update(encoded_name)
        digest.update(bytes.fromhex(file_digest))
        entries.append({"path": relative, "size": len(data), "sha256": file_digest})
    return {"sha256": digest.hexdigest(), "files": entries}


def fingerprint_manifested_parquet(manifest_path: str | Path) -> str:
    """Bind task data to manifest identity, shard order, and complete bytes."""
    from nanochat.training_routes.admission import parse_training_json

    manifest_path = Path(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = parse_training_json(manifest_bytes.decode("utf-8"))
    filenames = manifest.get("files") if isinstance(manifest, dict) else manifest
    if (not isinstance(filenames, list) or not filenames
            or any(not isinstance(name, str) or not name.endswith(".parquet")
                   or name in {".", ".."} or "/" in name or "\\" in name
                   for name in filenames)
            or len(filenames) != len(set(filenames))):
        raise ValueError(f"invalid task dataset manifest: {manifest_path}")
    digest = hashlib.sha256()
    digest.update(len(manifest_bytes).to_bytes(8, "big"))
    digest.update(manifest_bytes)
    for name in filenames:
        path = manifest_path.parent / name
        digest.update(len(name.encode("utf-8")).to_bytes(4, "big"))
        digest.update(name.encode("utf-8"))
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _source_snapshot(root: Path, path: Path, entries: list[dict]) -> None:
    """Archive only the files enumerated by the previously computed digest."""
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".snapshot-") as tmp:
        staged = Path(tmp) / path.name
        _write_source_tar(root, staged, entries)
        # Also catch additions and edits to files already consumed by tar.
        if source_fingerprint(root)["files"] != entries:
            raise ValueError("source changed while archiving: inventory or content mismatch")
        os.replace(staged, path)


def _write_source_tar(root: Path, staged: Path, entries: list[dict]) -> None:
    with staged.open("wb") as stream:
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for entry in entries:
                source = root / entry["path"]
                if source.is_symlink():
                    raise ValueError(f"source changed to a symlink: {entry['path']}")
                data = source.read_bytes()
                if len(data) != entry["size"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                    raise ValueError(f"source changed while archiving: {entry['path']}")
                info = tarfile.TarInfo(entry["path"])
                info.size = len(data)
                info.mode = 0o644
                info.mtime = 0
                archive.addfile(info, io.BytesIO(data))
        stream.flush()
        os.fsync(stream.fileno())


def git_revision(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            capture_output=True, check=False,
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_context(root):
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=root, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=root,
                           capture_output=True)
    from collections import Counter
    # Record status counts only. Untracked filenames may contain sensitive information.
    changes = Counter(line[:2].decode("ascii", errors="replace") for line in dirty.stdout.splitlines())
    return dict(branch=branch.stdout.strip() if not branch.returncode else None,
                dirty_state=bool(dirty.stdout) if not dirty.returncode else None,
                working_tree_changes=dict(changes) if not dirty.returncode else None)


def local_device_topology(rank: int, local_rank: int, device: torch.device) -> dict:
    """Describe one rank's actual device for a gathered run manifest."""
    entry = {"rank": rank, "local_rank": local_rank, "host": socket.gethostname(),
             "device_type": device.type}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        entry.update(device_name=properties.name,
                     compute_capability=[properties.major, properties.minor],
                     total_memory_bytes=properties.total_memory)
    return entry


def _write_json_atomic(path: Path, value: dict) -> None:
    staged = path.with_name(path.name + ".tmp")
    with staged.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staged, path)


def record_run_event(recorder, event, failure_message, *, step, master_process, ddp, **fields):
    """Write on rank zero and propagate a failed write before training continues."""
    status = [None]
    log_error = None
    if master_process:
        try:
            recorder.log(event, step=step, **fields)
        except Exception as error:
            log_error = error
            status[0] = f"{type(error).__name__}: {error}"
    if ddp:
        dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(f"{failure_message}: {status[0]}") from log_error


class RunRecorder:
    """One rank-zero writer for a training attempt and its local JSONL stream."""

    def __init__(self, output_dir: str | Path, phase: str, *, source_root: str | Path,
                 run_id: str | None = None, effective_config: dict | None = None,
                 data_fingerprints: dict | None = None, tokenizer_sha256: str | None = None,
                 source_checkpoint: dict | None = None, topology: list[dict] | None = None):
        if phase not in {"base", "sft", "dpo", "rl", "eval"}:
            raise ValueError(f"invalid run phase {phase!r}")
        self.run_id = run_id or os.environ.get("NANOCHAT_RUN_ID") or uuid4().hex
        if not re.fullmatch(r"[0-9a-f]{32}", self.run_id):
            raise ValueError("run_id must be a lowercase UUID hex string")
        self.attempt_id = uuid4().hex
        self.phase = phase
        self.directory = Path(output_dir) / "run_records" / self.run_id / self.attempt_id
        self.directory.mkdir(parents=True, exist_ok=False)
        source_root = Path(source_root).resolve()
        source = source_fingerprint(source_root)
        _source_snapshot(source_root, self.directory / "source.tar.gz", source["files"])
        effective = effective_config or {}
        device = None
        if effective.get("device_type") == "cuda" and torch.cuda.is_available():
            index = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(index)
            device = {"name": properties.name, "capability": [properties.major, properties.minor]}
        manifest = {
            "schema_version": 1,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "phase": self.phase,
            "started_at_utc": _utc_now(),
            "git_commit": git_revision(source_root),
            **git_context(source_root),
            "source_fingerprint": source["sha256"],
            "source_files": source["files"],
            "source_snapshot": "source.tar.gz",
            "dependency_lock_sha256": (
                hashlib.sha256((source_root / "uv.lock").read_bytes()).hexdigest()
                if (source_root / "uv.lock").is_file() and not (source_root / "uv.lock").is_symlink()
                else None
            ),
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "cuda_device": device,
                "variables": {key: os.environ[key] for key in ENVIRONMENT_KEYS if key in os.environ},
            },
            **({"fixture": True} if effective.get("fixture") else {}),
            "effective_config": {key: effective[key] for key in ACTUAL_CONFIG_KEYS if key in effective},
            "data_fingerprints": data_fingerprints or {},
            "tokenizer_sha256": tokenizer_sha256,
            "source_checkpoint": source_checkpoint,
            "topology": topology,
        }
        _write_json_atomic(self.directory / "manifest.json", manifest)
        self._stream = (self.directory / "events.jsonl").open("a", encoding="utf-8")
        self._sequence = 0
        self.log("started")

    def log(self, event: str, *, step: int | None = None, **fields) -> None:
        if not event or not isinstance(event, str):
            raise ValueError("event must be a nonempty string")
        row = {
            "schema_version": 1, "run_id": self.run_id, "attempt_id": self.attempt_id,
            "phase": self.phase, "sequence": self._sequence, "at_utc": _utc_now(),
            "event": event, "step": step, **fields,
        }
        self._stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self._stream.flush()
        self._sequence += 1

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> "RunRecorder":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
