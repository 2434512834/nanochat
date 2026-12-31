"""保存、验证并加载模型、优化器和训练状态 checkpoint。

保存时先写临时文件并验证，再发布元数据；加载时检查文件完整性与
模型配置兼容性。发布顺序关系到中断恢复，不能当作普通文件复制处理。
"""
import errno
import hashlib
import json
import logging
import math
import os
import pickle
import re
import stat
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
import torch.distributed as dist
from filelock import FileLock

from nanochat.checkpoint_execution import (
    EXECUTION_VERSION_FIELD, TRAINING_EXECUTION_VERSION, validate_training_execution,
)
from nanochat.common import apply_precision_policy, get_base_dir, resolve_precision_policy
from nanochat.disk_preflight import (
    DEFAULT_RESERVE_BYTES, check_free_space, checkpoint_policy, filesystem_report,
    require_persistent_storage,
)
from nanochat.base_rng import validate_base_rng
from nanochat.gpt import GPT
from nanochat.model_config import MODEL_CONFIG_BINDING_FIELDS, bind_model_config, legacy_qsa_runtime, parse_model_config
from nanochat.tokenizer import (
    MAX_TOKENIZER_VOCAB_SIZE, RustBPETokenizer, native_split_pattern, read_tokenizer_snapshot,
    tokenizer_artifact_info, tokenizer_sha256,
)
from nanochat.common import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT_VERSION = 2
CHECKPOINT_FAMILIES = {
    "base": "base_checkpoints", "cpt": "cpt_checkpoints", "sft": "chatsft_checkpoints",
    "distill": "distill_checkpoints", "dpo": "chatdpo_checkpoints", "rl": "chatrl_checkpoints",
    "rlvr": "rlvr_checkpoints",
}


def _checkpoint_family(root):
    return next((name for name, directory in CHECKPOINT_FAMILIES.items() if directory == Path(root).name), None)


class CheckpointError(ValueError):
    """A checkpoint is incomplete or incompatible with the requested model."""


class CheckpointCompatibilityError(CheckpointError):
    """A published checkpoint uses a format this reader cannot interpret."""


def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)


def model_config_from_checkpoint(meta_data):
    """Require the exact architecture and digest emitted by the writer."""
    return parse_model_config(meta_data, require_digest=True, allow_legacy_float16=True)


def _validate_model_state_layout(directory, step, config, weights):
    """Compare the global, unpublished state to the native model without allocating weights."""
    with torch.device("meta"):
        expected = GPT(config).state_dict()
    missing = expected.keys() - weights.keys()
    unexpected = weights.keys() - expected.keys()
    if missing or unexpected:
        raise _checkpoint_error(
            directory, step, f"model state does not match configuration: "
            f"missing keys {sorted(missing)[:5]}, unexpected keys {sorted(unexpected)[:5]}")
    for module, source in getattr(weights, "_metadata", {}).items():
        if "nanochat_expert_top_k" not in source:
            continue
        expected_k = expected._metadata.get(module, {}).get("nanochat_expert_top_k")
        if source["nanochat_expert_top_k"] != expected_k:
            raise _checkpoint_error(directory, step, f"model state expert_top_k mismatch for {module}: "
                                    f"expected {expected_k}, got {source['nanochat_expert_top_k']}")
    for name, tensor in expected.items():
        actual = weights[name]
        if not isinstance(actual, torch.Tensor) or actual.shape != tensor.shape:
            shape = tuple(actual.shape) if isinstance(actual, torch.Tensor) else type(actual).__name__
            raise _checkpoint_error(directory, step, f"model state shape mismatch for {name}: "
                                    f"expected {tuple(tensor.shape)}, got {shape}")


def _validate_chat_state(metadata):
    from nanochat.chat_protocol import checkpoint_chat_protocol, SFT_RESUME_VERSION, RL_RESUME_VERSION
    checkpoint_chat_protocol(metadata)
    for key, expected in (("sft_resume", SFT_RESUME_VERSION), ("rl_resume", RL_RESUME_VERSION)):
        if key in metadata:
            version = metadata[key].get("format_version")
            if type(version) is not int or version != expected:
                raise ValueError(f"Unsupported {key} format version {version!r}, expected {expected}")


@lru_cache(maxsize=8)
def _optimizer_filename(step, rank):
    return f"optim_{step:06d}_rank{rank:d}.pt"


def _checkpoint_filenames(step, ranks):
    return [f"model_{step:06d}.pt", *(_optimizer_filename(step, rank) for rank in ranks)]


@contextmanager
def _checkpoint_reader(path):
    # A FIFO would block on open before we could inspect its descriptor.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"checkpoint entry is not a regular file: {path}")
        yield stream


def _read_checkpoint_bytes(path):
    with _checkpoint_reader(path) as stream:
        return stream.read()


def _file_record(path):
    """Hash a regular checkpoint file without following a final symlink."""
    with _checkpoint_reader(path) as stream:
        digest = hashlib.sha256()
        size = 0
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"path": path.name, "size": size, "sha256": digest.hexdigest()}


def _manifest_schema(directory, step, metadata):
    """Validate the v2 inventory before opening any listed file."""
    manifest = metadata.get("checkpoint_manifest")
    if (not isinstance(manifest, dict) or set(manifest) != {"version", "files"}
            or type(manifest.get("version")) is not int or manifest["version"] != 2):
        raise _checkpoint_error(directory, step, "missing or invalid v2 checkpoint manifest")
    records = manifest.get("files")
    if not isinstance(records, list):
        raise _checkpoint_error(directory, step, "v2 checkpoint manifest files must be a list")
    by_path = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"path", "size", "sha256"}:
            raise _checkpoint_error(directory, step, "invalid v2 checkpoint manifest entry")
        name, size, digest = record["path"], record["size"], record["sha256"]
        if (not isinstance(name, str) or not name or name in {".", ".."}
                or Path(name).is_absolute() or Path(name).name != name
                or "/" in name or "\\" in name or ".." in Path(name).parts):
            raise _checkpoint_error(directory, step, f"unsafe v2 checkpoint manifest path: {name!r}")
        if name in by_path:
            raise _checkpoint_error(directory, step, f"duplicate v2 checkpoint manifest path: {name}")
        if type(size) is not int or size <= 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise _checkpoint_error(directory, step, f"invalid v2 checkpoint manifest size or SHA-256 for {name}")
        by_path[name] = record
    expected = set(_checkpoint_filenames(step, metadata["optimizer_ranks"]))
    if set(by_path) != expected:
        raise _checkpoint_error(directory, step, "v2 checkpoint manifest does not match model and optimizer rank set")
    return by_path


def _verify_manifest_files(directory, step, metadata, *, optimizer_ranks=()):
    """Verify the files needed for model use or exact training resume."""
    records = _manifest_schema(directory, step, metadata)
    names = _checkpoint_filenames(step, optimizer_ranks)
    for name in names:
        path = directory / name
        try:
            if path.is_symlink():
                raise ValueError("symbolic link is not allowed")
            actual = _file_record(path)
        except (OSError, ValueError) as error:
            raise _checkpoint_error(directory, step, f"cannot verify {name}: {error}") from error
        expected = records[name]
        if actual["size"] != expected["size"] or actual["sha256"] != expected["sha256"]:
            if name.startswith("model_"):
                message = "model weights do not match the checkpoint manifest"
            else:
                message = f"optimizer shard {name} does not match the checkpoint manifest"
            raise _checkpoint_error(directory, step, message)


def _checkpoint_error(directory, step, message):
    return CheckpointError(f"Checkpoint {directory} step {step}: {message}")


def _save_torch(path, data):
    with path.open("wb") as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _save_bytes(path, data):
    with path.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _estimate_serialized_tensor_bytes(data):
    """Estimate torch.save storage bytes without copying tensor contents."""
    total = 0
    seen_storages = set()
    stack = [data]
    while stack:
        value = stack.pop()
        if isinstance(value, torch.Tensor):
            try:
                storage = value.untyped_storage()
                key = (str(value.device), storage.data_ptr(), storage.nbytes())
                if key not in seen_storages:
                    seen_storages.add(key)
                    total += storage.nbytes()
            except (RuntimeError, NotImplementedError):
                # Sparse tensor storage APIs differ; its dense logical size is
                # a conservative estimate for the preflight only.
                total += value.numel() * value.element_size()
        elif isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
        elif isinstance(value, (bytes, bytearray)):
            total += len(value)
    return total


def _estimate_checkpoint_write_bytes(model_data, optimizer_data, meta_data, tokenizer, rank, directory):
    local_bytes = _estimate_serialized_tensor_bytes(optimizer_data) if optimizer_data is not None else 0
    if rank == 0:
        local_bytes += _estimate_serialized_tensor_bytes(model_data)
        local_bytes += len(json.dumps(meta_data).encode("utf-8"))
        snapshot = tokenizer.to_snapshot_bytes()
        digest = hashlib.sha256(snapshot).hexdigest()
        if not (directory / "tokenizers" / f"{digest}.json").exists():
            local_bytes += len(snapshot)
    # torch.save containers, filesystem metadata and temporary publication have overhead.
    return int(local_bytes * 1.25) + 16 * 1024 * 1024


def _sync_directory(directory):
    if os.name != "posix":
        return
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    except OSError as error:
        if error.errno not in {errno.EINVAL, errno.ENOTSUP}:
            raise
        logger.warning("Cannot sync checkpoint directory on this filesystem: %s", directory)
    finally:
        os.close(descriptor)


def _check_tokenizer_directory(directory, step):
    tokenizer_dir = directory / "tokenizers"
    if tokenizer_dir.is_symlink():
        raise _checkpoint_error(directory, step, "tokenizer snapshot directory symbolic link is not allowed")
    return tokenizer_dir


def _bind_training_state(metadata):
    """Index canonical v2 fields without duplicating per-rank RNG or sampler state."""
    step = metadata["step"]
    ranks = metadata["optimizer_ranks"]
    stage = metadata.get("stage_training") or {}
    sft, rl = metadata.get("sft_resume") or {}, metadata.get("rl_resume") or {}
    metadata["checkpoint_kind"] = checkpoint_policy(metadata["checkpoint_policy"])["kind"]
    metadata.setdefault("parent_checkpoint_id", metadata.get("source_checkpoint_id")
                        or (stage.get("source") or {}).get("checkpoint_id"))
    metadata.setdefault("global_step", step)
    metadata.setdefault("optimizer_step", rl.get("successful_update_step", step) if ranks else None)
    metadata["tokenizer_hash"] = metadata["tokenizer"]["sha256"]
    identity = sft.get("data_fingerprint") or rl.get("data_fingerprint")
    if not identity and stage.get("inputs"):
        records = json.dumps(stage["inputs"], sort_keys=True, allow_nan=False, separators=(",", ":"))
        identity = hashlib.sha256(records.encode()).hexdigest()
    if not identity:
        data = (metadata.get("dataloader") or {}).get("states") or []
        if data:
            identity = (data[0].get("config") or {}).get("dataset_signature")
    metadata.setdefault("dataset_hash", identity or metadata.get("campaign_dataset_sha256"))
    fields = {"optimizer_state": [_optimizer_filename(step, rank) for rank in ranks]}
    if "sft_resume" in metadata:
        fields.update(scheduler_state="sft_resume.config", rng_state="sft_resume.rank_states[].rng",
                      data_cursor="sft_resume.rank_states[].packer")
    elif "rl_resume" in metadata:
        fields.update(scheduler_state="rl_resume.config", rng_state="rl_resume.rank_states[].rng",
                      data_cursor="rl_resume.rank_states[].local_example_cursor")
    elif "stage_resume" in metadata:
        fields.update(scheduler_state="stage_resume.contract", rng_state="optimizer_state[].stage_rng",
                      data_cursor="stage_resume.completed", sampling_state="optimizer_state[].stage_rng.sampler")
    elif "loop_state" in metadata and "dataloader" in metadata:
        fields.update(scheduler_state="training_schedule", rng_state="loop_state.torch_rng_states",
                      data_cursor="dataloader.states")
    for key in ("sampling_state", "monitor_state", "budget_state"):
        if key in metadata:
            fields[key] = key
    metadata["training_state_locations"] = fields


def _state_sha256(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sft_packers_sha256(metadata):
    """Bind every rank in order, keeping scratch space local to one packer."""
    resume = metadata.get("sft_resume")
    rows = resume.get("rank_states") if isinstance(resume, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    digests = []
    for row in rows:
        packer = row.get("packer") if isinstance(row, dict) else None
        if not isinstance(packer, dict):
            return None
        # JSON object keys become strings. Normalize integer counters before
        # sorting so numeric ordering (2, 10) cannot change after a round trip.
        wire = packer.copy()
        for key in ("read_counts", "packed_counts"):
            counts = packer.get(key)
            if isinstance(counts, dict) and counts and isinstance(next(iter(counts)), int):
                wire[key] = {str(index): value for index, value in counts.items()}
        digests.append(_state_sha256(wire))
    return _state_sha256(digests)


def _training_data_identity_sha256(metadata):
    if "training_data_identity" not in metadata:
        return None
    identity = metadata["training_data_identity"]
    if not isinstance(identity, dict):
        raise ValueError("Invalid checkpoint training data identity")
    return _state_sha256(identity)


def _stage_data_exposure_sha256(metadata):
    version = metadata.get("data_exposure_binding_version")
    if version is None:
        return None
    exposure = metadata.get("local_data_exposure")
    stage = metadata.get("stage_training") or {}
    parent = stage.get("source") or metadata.get("sft_parent") or metadata.get("data_exposure_parent")
    if version != 1 or not isinstance(exposure, dict) or exposure.get("strict") is not True or not parent:
        raise ValueError("Invalid strict stage data exposure binding")
    return _state_sha256({"exposure": exposure, "parent": parent, "reference": stage.get("reference")})


def _publish_checkpoint(directory, stage, step, checkpoint_id, model_data, meta_data,
                        tokenizer, digest, ranks, model_binding):
    model_name = f"model_{step:06d}.pt"
    meta_name = f"meta_{step:06d}.json"
    tokenizer_dir = _check_tokenizer_directory(directory, step)
    tokenizer_dir.mkdir(exist_ok=True)
    _check_tokenizer_directory(directory, step)
    snapshot_path = tokenizer_dir / f"{digest}.json"
    if tokenizer.enc._pat_str != native_split_pattern(tokenizer.pretokenizer):
        raise ValueError("Unapproved tokenizer split pattern for checkpoint")
    snapshot = tokenizer.to_snapshot_bytes()
    if snapshot_path.is_symlink():
        raise _checkpoint_error(directory, step, f"tokenizer snapshot symbolic link is not allowed: {snapshot_path}")
    if snapshot_path.exists():
        if read_tokenizer_snapshot(snapshot_path) != snapshot:
            raise _checkpoint_error(directory, step, f"existing tokenizer snapshot is corrupt: {snapshot_path}")
    else:
        snapshot_stage = stage / snapshot_path.name
        _save_bytes(snapshot_stage, snapshot)
        if read_tokenizer_snapshot(snapshot_stage) != snapshot:
            raise _checkpoint_error(directory, step, f"could not verify staged tokenizer snapshot: {snapshot_stage}")
        os.replace(snapshot_stage, snapshot_path)
    _sync_directory(tokenizer_dir)

    if (meta_data.get("local_data_exposure") or {}).get("strict") is True:
        meta_data = {**meta_data, "data_exposure_binding_version": 1}
    data_identity_sha256 = _training_data_identity_sha256(meta_data)
    exposure_sha256 = _stage_data_exposure_sha256(meta_data)
    # Dataset identity alone cannot detect a valid-looking edit to a saved
    # cursor or pending document offset. Bind the exact replay state as well.
    replay = meta_data.get("dataloader") if ranks else None
    execution_binding = {EXECUTION_VERSION_FIELD: TRAINING_EXECUTION_VERSION} if ranks else {}
    replay_bindings = dict(execution_binding)
    if replay is not None:
        replay_bindings["dataloader_sha256"] = _state_sha256(replay)
    if ranks and "sft_resume" in meta_data:
        packer_digest = _sft_packers_sha256(meta_data)
        if packer_digest is None:
            raise _checkpoint_error(directory, step, "missing SFT packer replay state")
        replay_bindings["sft_packers_sha256"] = packer_digest
    _save_torch(stage / model_name, {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_id": checkpoint_id,
        "tokenizer_sha256": digest,
        "model_config_sha256": model_binding["model_config_sha256"],
        **({"training_data_identity_sha256": data_identity_sha256} if data_identity_sha256 else {}),
        **({"stage_data_exposure_sha256": exposure_sha256} if exposure_sha256 else {}),
        **replay_bindings,
        "model_state_dict": model_data,
    })
    _check_state_rank_alignment(directory, step, meta_data, ranks)
    filenames = _checkpoint_filenames(step, ranks)
    manifest = {"version": 2, "files": [_file_record(stage / name) for name in filenames]}
    tokenizer_binding = {"sha256": digest, "versions": tokenizer.get_encoding_versions()}
    target_size = getattr(tokenizer, "_target_vocab_size", None)
    if target_size is not None:
        tokenizer_binding["target_vocab_size"] = target_size
    metadata = {
        **meta_data,
        **model_binding,
        **execution_binding,
        "step": step,
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_id": checkpoint_id,
        "tokenizer": tokenizer_binding,
        "optimizer_ranks": ranks,
        "checkpoint_manifest": manifest,
        "checkpoint_saved_wall_time": time.time(),
    }
    if "checkpoint_policy" in metadata:
        _bind_training_state(metadata)
    _validate_chat_state(metadata)
    _save_bytes(stage / meta_name, json.dumps(metadata, indent=2, allow_nan=False).encode("utf-8"))
    for filename in filenames:
        os.replace(stage / filename, directory / filename)
    _sync_directory(directory)
    os.replace(stage / meta_name, directory / meta_name)
    _sync_directory(directory)
    logger.info("Published checkpoint %s step %d", directory, step)


def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0, *,
                    tokenizer, tokenizer_verified=True):
    """Save immutable step files, publishing metadata after every expected rank has saved."""
    directory = Path(checkpoint_dir).resolve()
    # Model-only saves are called by rank zero, including during distributed RL.
    distributed = optimizer_data is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    # Use the actual rank for collective control flow. A bad caller-provided rank
    # must fail on all workers rather than skipping one worker's first collective.
    actual_rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    ranks = list(range(world_size)) if optimizer_data is not None else []

    with ExitStack() as resources:
        preparation = [None]
        preparation_error = None
        if actual_rank == 0:
            try:
                if type(step) is not int or step < 0:
                    raise ValueError("checkpoint step must be a nonnegative integer")
                policy = (checkpoint_policy(meta_data["checkpoint_policy"])
                          if "checkpoint_policy" in meta_data else None)
                if policy and policy["persistent"]:
                    require_persistent_storage(filesystem_report(directory))
                directory.mkdir(parents=True, exist_ok=True)
                resources.enter_context(FileLock(str(directory / f".step_{step:06d}.lock")))
                if (directory / f"meta_{step:06d}.json").exists():
                    raise ValueError("already published")
                stage = resources.enter_context(TemporaryDirectory(prefix=f".step_{step:06d}-", dir=directory))
                preparation[0] = (stage, uuid4().hex, step, policy, None)
            except Exception as error:
                preparation_error = error
                preparation[0] = (None, None, None, None, str(error))
        if distributed:
            dist.broadcast_object_list(preparation, src=0)
        stage_path, checkpoint_id, primary_step, policy, problem = preparation[0]
        if problem is not None:
            raise _checkpoint_error(directory, step, problem) from preparation_error
        stage = Path(stage_path)

        estimate_error = None
        try:
            if type(rank) is not int or rank != actual_rank:
                raise ValueError(f"unexpected saving rank {rank}")
            if type(step) is not int or step != primary_step:
                raise ValueError("checkpoint step differs across ranks")
            if not tokenizer_verified:
                raise ValueError("cannot save a verified binding with an unverified tokenizer")
            if actual_rank == 0 and not isinstance(model_data, dict):
                raise ValueError("model state must be a dictionary")
            if optimizer_data is not None:
                if not isinstance(optimizer_data, dict):
                    raise ValueError("optimizer state must be a dictionary")
                validate_training_execution(meta_data, publishing=True)
            local_policy = (checkpoint_policy(meta_data["checkpoint_policy"])
                            if "checkpoint_policy" in meta_data else None)
            if local_policy != policy:
                raise ValueError("checkpoint policy differs across ranks")
            if policy is None or policy["check_finite"]:
                from nanochat.training_ops.health import require_finite_state
                require_finite_state(model_data, optimizer_data, step if "stage_resume" in meta_data else None)
            local_estimate = _estimate_checkpoint_write_bytes(
                model_data, optimizer_data, meta_data, tokenizer, rank, directory,
            )
            estimate_status = (local_estimate, None)
        except Exception as error:
            estimate_error = error
            estimate_status = (None, str(error))
        estimates = [estimate_status] if not distributed else [None] * world_size
        if distributed:
            dist.all_gather_object(estimates, estimate_status)
        for estimate_rank, (_, error) in enumerate(estimates):
            if error is not None:
                raise _checkpoint_error(directory, step, f"rank {estimate_rank} could not estimate checkpoint size: {error}") from estimate_error
        preflight = [None]
        preflight_error = None
        if rank == 0:
            try:
                estimate = sum(size for size, _ in estimates)
                check_free_space(directory, max(estimate, policy["estimated_version_bytes"] if policy else 0),
                                 reserve_bytes=policy["reserve_bytes"] if policy else DEFAULT_RESERVE_BYTES,
                                 label=f"checkpoint step {step}")
            except Exception as error:
                preflight_error = error
                preflight[0] = str(error)
        if distributed:
            dist.broadcast_object_list(preflight, src=0)
        if preflight[0] is not None:
            raise _checkpoint_error(directory, step, f"disk preflight failed: {preflight[0]}") from preflight_error

        shard_error = None
        try:
            config = parse_model_config(
                meta_data, require_digest=bool(MODEL_CONFIG_BINDING_FIELDS.intersection(meta_data)))
            model_binding = bind_model_config(config)
            if actual_rank == 0:
                _validate_model_state_layout(directory, step, config, model_data)
            _check_vocab_size(directory, step, meta_data, tokenizer)
            digest = tokenizer_sha256(tokenizer)
            if optimizer_data is not None:
                _save_torch(stage / _optimizer_filename(step, rank), {
                    "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
                    "checkpoint_id": checkpoint_id,
                    "rank": rank,
                    "optimizer_state_dict": optimizer_data,
                })
            status = (digest, model_binding["model_config_sha256"], None)
        except Exception as error:
            shard_error = error
            status = (None, None, str(error))
        statuses = [status] if not distributed else [None] * world_size
        if distributed:
            dist.all_gather_object(statuses, status)
        for shard_rank, (_, _, problem) in enumerate(statuses):
            if problem is not None:
                raise _checkpoint_error(directory, step, f"rank {shard_rank} could not save: {problem}") from shard_error
        if len({fingerprint for fingerprint, _, _ in statuses}) != 1:
            raise _checkpoint_error(directory, step, "tokenizer fingerprints differ across ranks")
        if len({fingerprint for _, fingerprint, _ in statuses}) != 1:
            raise _checkpoint_error(directory, step, "model config fingerprints differ across ranks")

        publication = [None]
        publication_error = None
        if rank == 0:
            try:
                _publish_checkpoint(directory, stage, step, checkpoint_id, model_data, meta_data,
                                    tokenizer, digest, ranks, model_binding)
            except Exception as error:
                publication_error = error
                publication[0] = str(error)
        if distributed:
            dist.broadcast_object_list(publication, src=0)
        if publication[0] is not None:
            raise _checkpoint_error(directory, step, publication[0]) from publication_error
        return checkpoint_id


def _check_vocab_size(directory, step, meta_data, tokenizer):
    config = meta_data.get("model_config")
    vocab_size = config.get("vocab_size") if isinstance(config, dict) else None
    if type(vocab_size) is not int or vocab_size != tokenizer.get_vocab_size():
        raise _checkpoint_error(
            directory, step,
            f"tokenizer vocab size {tokenizer.get_vocab_size()} does not match model vocab size {vocab_size}",
        )


def _read_metadata(directory, step):
    from nanochat.training_routes.admission import parse_training_json

    try:
        metadata_path = directory / f"meta_{step:06d}.json"
        if metadata_path.is_symlink():
            raise ValueError("checkpoint metadata symbolic link is not allowed")
        metadata = parse_training_json(_read_checkpoint_bytes(metadata_path).decode("utf-8"))
    except (OSError, ValueError) as error:
        raise _checkpoint_error(directory, step, f"cannot read checkpoint metadata: {error}") from error
    if not isinstance(metadata, dict):
        raise _checkpoint_error(directory, step, "metadata must be a JSON object")
    version = metadata.get("checkpoint_format_version")
    if type(version) is not int or version != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointCompatibilityError(
            f"Checkpoint {directory} step {step}: unsupported checkpoint metadata version {version!r}. "
            f"Expected version {CHECKPOINT_FORMAT_VERSION}."
        )
    if "checkpoint_policy" in metadata and not isinstance(metadata.get("tokenizer"), dict):
        raise _checkpoint_error(directory, step, "missing or invalid tokenizer binding")
    try:
        _validate_chat_state(metadata)
        if "checkpoint_policy" in metadata:
            policy = checkpoint_policy(metadata["checkpoint_policy"])
            if metadata.get("checkpoint_kind") != policy["kind"]:
                raise ValueError("checkpoint kind differs from publication policy")
            if metadata.get("tokenizer_hash") != metadata.get("tokenizer", {}).get("sha256"):
                raise ValueError("checkpoint tokenizer_hash conflicts with tokenizer binding")
    except ValueError as error:
        raise CheckpointCompatibilityError(f"Checkpoint {directory} step {step}: {error}") from error
    checkpoint_id = metadata.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or not re.fullmatch(r"[0-9a-f]{32}", checkpoint_id):
        raise _checkpoint_error(directory, step, "invalid checkpoint ID")
    if type(metadata.get("step")) is not int or metadata["step"] != step:
        raise _checkpoint_error(directory, step, "metadata step does not match the requested step")
    ranks = metadata.get("optimizer_ranks")
    if not isinstance(ranks, list) or any(type(rank) is not int for rank in ranks) or ranks != list(range(len(ranks))):
        raise _checkpoint_error(directory, step, "invalid optimizer rank list")
    _manifest_schema(directory, step, metadata)
    try:
        model_config_from_checkpoint(metadata)
    except ValueError as error:
        raise CheckpointCompatibilityError(f"Checkpoint {directory} step {step}: {error}") from error
    return metadata


def _read_torch(path, device, directory, step, *, mmap=False):
    try:
        options = {"mmap": True} if mmap else {}
        return torch.load(path, map_location=device, weights_only=True, **options)
    except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError) as error:
        raise _checkpoint_error(directory, step, f"cannot load {path.name}: {error}") from error


def _check_loaded_state(directory, step, metadata, *, model=None, optimizer=None, rank=0):
    # A valid manifest proves byte integrity, including for older writers
    # that did not check finiteness before publishing.
    if metadata.get("checkpoint_kind") == "diagnostic":
        return
    from nanochat.training_ops.health import require_finite_state
    try:
        require_finite_state(model, optimizer, step if "stage_resume" in metadata else None)
    except (ValueError, FloatingPointError) as error:
        raise _checkpoint_error(directory, step, f"rank {rank}: {error}") from error


def _read_model_state(directory, step, metadata, device="cpu", *, mmap=True, verify_replay=False):
    """Map the archive for selection, or materialize the same verified weights for loading."""
    model_data = _read_torch(directory / f"model_{step:06d}.pt", device, directory, step, mmap=mmap)
    if not isinstance(model_data, dict):
        raise _checkpoint_error(directory, step, "model file must contain a state dict")
    field = "model_config_sha256"
    actual = model_data.get(field)
    if not isinstance(actual, str) or actual != metadata.get(field):
        raise CheckpointCompatibilityError(
            f"Checkpoint {directory} step {step}: model config SHA-256 binding differs between weights and metadata"
        )
    if (type(model_data.get("checkpoint_format_version")) is not int
            or model_data["checkpoint_format_version"] != CHECKPOINT_FORMAT_VERSION
            or model_data.get("checkpoint_id") != metadata["checkpoint_id"]
            or not isinstance(model_data.get("model_state_dict"), dict)):
        raise _checkpoint_error(directory, step, "model weights do not match the checkpoint metadata")
    binding = metadata.get("tokenizer")
    if not isinstance(binding, dict) or model_data.get("tokenizer_sha256") != binding.get("sha256"):
        raise _checkpoint_error(directory, step, "model tokenizer SHA-256 mismatch between weights and metadata")
    try:
        data_identity_sha256 = _training_data_identity_sha256(metadata)
        exposure_sha256 = _stage_data_exposure_sha256(metadata)
    except ValueError as error:
        raise _checkpoint_error(directory, step, str(error)) from error
    if model_data.get("training_data_identity_sha256") != data_identity_sha256:
        raise _checkpoint_error(directory, step, "training data identity SHA-256 mismatch between weights and metadata")
    if model_data.get("stage_data_exposure_sha256") != exposure_sha256:
        raise _checkpoint_error(directory, step, "stage data exposure SHA-256 mismatch between weights and metadata")
    if verify_replay and metadata["optimizer_ranks"]:
        if model_data.get(EXECUTION_VERSION_FIELD) != metadata.get(EXECUTION_VERSION_FIELD):
            raise _checkpoint_error(directory, step, "training execution version binding differs")
        replay = metadata.get("dataloader")
        expected = _state_sha256(replay) if replay is not None else None
        if model_data.get("dataloader_sha256") != expected:
            raise _checkpoint_error(directory, step, "dataloader replay SHA-256 missing or mismatched")
        if model_data.get("sft_packers_sha256") != _sft_packers_sha256(metadata):
            raise _checkpoint_error(directory, step, "SFT packer replay SHA-256 missing or mismatched")
    _check_loaded_state(directory, step, metadata, model=model_data["model_state_dict"])
    config = model_config_from_checkpoint(metadata)
    if config.compute_dtype == "float16":
        config = replace(config, compute_dtype="float32")
    _validate_model_state_layout(directory, step, config, model_data["model_state_dict"])
    return model_data["model_state_dict"]


def _tokenizer_snapshot_path(directory, step, binding):
    digest = binding.get("sha256") if isinstance(binding, dict) else None
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise _checkpoint_error(directory, step, "missing or invalid tokenizer fingerprint")
    return _check_tokenizer_directory(directory, step) / f"{digest}.json"


def _verify_bound_tokenizer_snapshot(directory, step, binding):
    snapshot_path = _tokenizer_snapshot_path(directory, step, binding)
    digest = binding["sha256"]
    versions = binding.get("versions", {})
    if not isinstance(versions, dict) or any(not isinstance(version, str) for version in versions.values()):
        raise _checkpoint_error(directory, step, "invalid tokenizer version metadata")
    try:
        if snapshot_path.is_symlink():
            raise ValueError("symbolic link is not allowed")
        snapshot = read_tokenizer_snapshot(snapshot_path)
    except (OSError, ValueError) as error:
        raise _checkpoint_error(directory, step, f"cannot read tokenizer snapshot {snapshot_path}: {error}") from error
    actual = hashlib.sha256(snapshot).hexdigest()
    if actual != digest:
        raise _checkpoint_error(directory, step, f"tokenizer snapshot SHA-256 mismatch: expected {digest}, got {actual}")
    return snapshot, versions


def _load_bound_tokenizer(directory, step, snapshot, versions, *, expected_vocab_size):
    try:
        return RustBPETokenizer.from_snapshot_bytes(
            snapshot, versions=versions, expected_vocab_size=expected_vocab_size,
        )
    except (TypeError, ValueError) as error:
        raise _checkpoint_error(directory, step, f"invalid tokenizer snapshot: {error}") from error


def _load_optimizer_checkpoint(directory, step, device, rank, required, meta_data, *, mmap=False):
    optimizer_path = directory / _optimizer_filename(step, rank)
    if rank not in meta_data["optimizer_ranks"]:
        if required:
            raise _checkpoint_error(directory, step, f"no optimizer shard was saved for rank {rank}")
        return None
    data = _read_torch(optimizer_path, device, directory, step, mmap=mmap)
    if (not isinstance(data, dict) or type(data.get("checkpoint_format_version")) is not int
            or data["checkpoint_format_version"] != CHECKPOINT_FORMAT_VERSION
            or data.get("checkpoint_id") != meta_data["checkpoint_id"]
            or type(data.get("rank")) is not int or data["rank"] != rank
            or not isinstance(data.get("optimizer_state_dict"), dict)):
        raise _checkpoint_error(directory, step, f"optimizer shard for rank {rank} does not match the checkpoint")
    optimizer_data = data["optimizer_state_dict"]
    _check_loaded_state(directory, step, meta_data, optimizer=optimizer_data, rank=rank)
    log0(f"Loaded optimizer state from: {optimizer_path}")
    return optimizer_data


@contextmanager
def optimizer_restore_guard(stage, *, checkpoint_id=None):
    """All ranks must finish local restore before any enters the next collective."""
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        yield
        return
    failure = None
    try:
        yield
    except Exception as error:
        failure = f"rank {dist.get_rank()}: {type(error).__name__}: {error}"
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, (failure, checkpoint_id))
    failures, checkpoint_ids = zip(*reports)
    if any(failures):
        raise ValueError(f"{stage} optimizer restore failed: " + "; ".join(filter(None, failures)))
    if len(set(checkpoint_ids)) != 1:
        raise ValueError(f"{stage} optimizer restore failed: ranks loaded different checkpoints")


def load_optimizer_checkpoint(checkpoint_dir, step, device, rank=0, *, required=True,
                              expected_checkpoint_id=None, exact_resume=False):
    """Load an optimizer shard, optionally bound to a known model and training trajectory."""
    directory = Path(checkpoint_dir).resolve()
    meta_data = _read_metadata(directory, step)
    if expected_checkpoint_id is not None and meta_data["checkpoint_id"] != expected_checkpoint_id:
        raise _checkpoint_error(directory, step, "checkpoint was replaced after loading model weights")
    ranks = meta_data["optimizer_ranks"]
    _check_state_rank_alignment(directory, step, meta_data, ranks)
    if exact_resume:
        _verify_training_execution(directory, step, meta_data)
    verify_ranks = ranks if required else ([rank] if rank in ranks else [])
    _verify_manifest_files(directory, step, meta_data, optimizer_ranks=verify_ranks)
    _read_model_state(directory, step, meta_data, verify_replay=True)
    _verify_bound_tokenizer_snapshot(directory, step, meta_data.get("tokenizer"))
    return _load_optimizer_checkpoint(directory, step, device, rank, required, meta_data)


def _archive_versions(directory, step, metadata):
    """Bound a single acceptance read. These identities never replace manifest hashes."""
    paths = [directory / name for name in _checkpoint_filenames(step, metadata["optimizer_ranks"])]
    paths.append(directory / f"meta_{step:06d}.json")
    paths.append(_tokenizer_snapshot_path(directory, step, metadata.get("tokenizer")))
    versions = []
    for path in paths:
        try:
            info = path.lstat()
        except OSError as error:
            raise _checkpoint_error(directory, step, f"cannot inspect {path.name}: {error}") from error
        if not stat.S_ISREG(info.st_mode):
            raise _checkpoint_error(directory, step, f"not a regular checkpoint file: {path.name}")
        versions.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return versions


def load_checkpoint_with_tokenizer(checkpoint_dir, step, device, load_optimizer=False, rank=0, *,
                                   mmap=False, expected_resume=None, validate_metadata=None):
    """Optionally audit every resume shard against the metadata selected by the campaign."""
    directory = Path(checkpoint_dir).resolve()
    meta_data = _read_metadata(directory, step)
    if validate_metadata is not None:
        validate_metadata(meta_data)
    if expected_resume is not None:
        if not load_optimizer:
            raise ValueError("Resume inspection requires load_optimizer=True")
        if meta_data != expected_resume or meta_data.get("checkpoint_kind") == "diagnostic":
            raise _checkpoint_error(directory, step, "checkpoint differs from the selected resume metadata")
        _verify_resume_metadata(directory, step, meta_data)
        versions_before = _archive_versions(directory, step, meta_data)
    elif load_optimizer:
        _check_state_rank_alignment(directory, step, meta_data, meta_data["optimizer_ranks"])
    _verify_manifest_files(directory, step, meta_data,
                           optimizer_ranks=meta_data["optimizer_ranks"] if load_optimizer else [])
    snapshot, versions = _verify_bound_tokenizer_snapshot(directory, step, meta_data.get("tokenizer"))
    tokenizer = _load_bound_tokenizer(
        directory, step, snapshot, versions, expected_vocab_size=meta_data["model_config"]["vocab_size"],
    )
    _check_vocab_size(directory, step, meta_data, tokenizer)
    tokenizer._artifact_path = _tokenizer_snapshot_path(directory, step, meta_data["tokenizer"])
    target_size = meta_data["tokenizer"].get("target_vocab_size")
    if target_size is not None:
        if type(target_size) is not int or not tokenizer.get_vocab_size() <= target_size <= MAX_TOKENIZER_VOCAB_SIZE:
            raise _checkpoint_error(directory, step, "invalid tokenizer target vocabulary size")
        tokenizer._target_vocab_size = target_size
    model_data = _read_model_state(directory, step, meta_data, device, mmap=mmap, verify_replay=load_optimizer)
    optimizer_data = None
    if load_optimizer:
        optimizer_data = _load_optimizer_checkpoint(directory, step, device, rank, True, meta_data, mmap=mmap)
    if expected_resume is not None:
        _inspect_resume_shards(directory, step, meta_data, loaded_rank=rank, loaded_shard=optimizer_data)
        if (_read_metadata(directory, step) != meta_data
                or _archive_versions(directory, step, meta_data) != versions_before):
            raise _checkpoint_error(directory, step, "checkpoint changed during resume inspection")
    integrity = "sha256_model_and_optimizer" if load_optimizer else "sha256_model"
    meta_data.update(checkpoint_dir=str(directory), tokenizer_verified=True,
                     model_config_verified=True, checkpoint_file_integrity=integrity)
    if "chat_protocol" in meta_data:
        tokenizer.chat_protocol_version = meta_data["chat_protocol"]["version"]
    return model_data, optimizer_data, meta_data, tokenizer


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0):
    model_data, optimizer_data, meta_data, _ = load_checkpoint_with_tokenizer(
        checkpoint_dir, step, device, load_optimizer, rank,
    )
    return model_data, optimizer_data, meta_data


def build_model(checkpoint_dir, step, device, phase, *, attention_backend=None,
                precision_policy=None, qsa_overrides=None,
                allow_precision_change=False, expert_group=None, attention_selector=None,
                preserve_sft_backend=False, packed_attention=False, preserve_stage_backend=False):
    """
    A bunch of repetitive code to build a model from a given checkpoint.
    Returns:
    - base model - uncompiled, not wrapped in DDP
    - tokenizer
    - meta data saved during base model training
    """
    assert phase in ["train", "eval"], f"Invalid phase: {phase}"
    model_data, _, meta_data, tokenizer = load_checkpoint_with_tokenizer(
        checkpoint_dir, step, device if expert_group is None else torch.device("cpu"),
        mmap=expert_group is not None,
    )
    model_config = model_config_from_checkpoint(meta_data)
    legacy_paged, legacy_flashinfer = legacy_qsa_runtime(meta_data)
    if phase == "train" and legacy_flashinfer:
        raise CheckpointCompatibilityError("This checkpoint selected inference-only FlashInfer QSA")
    paged_cache = legacy_paged if phase == "eval" else False
    flashinfer = legacy_flashinfer
    changed_qsa = False
    if qsa_overrides is not None:
        # Apply only execution settings after verifying the saved configuration.
        # Never edit training metadata or let an override reach a resume.
        from nanochat.attention.config import QSA_DEFAULTS, validate_qsa_options
        if phase != "eval" or model_config.qsa_budget is None:
            raise CheckpointCompatibilityError("QSA overrides require a GDN+QSA evaluation model")
        if not isinstance(qsa_overrides, dict) or qsa_overrides.keys() - (QSA_DEFAULTS.keys() | {"qsa_paged_cache"}):
            raise CheckpointCompatibilityError("Only QSA execution settings can be overridden")
        options = dict(qsa_overrides)
        paged_cache = options.pop("qsa_paged_cache", paged_cache)
        if type(paged_cache) is not bool:
            raise CheckpointCompatibilityError("QSA Paged Cache must be a boolean")
        requested = options.get("qsa_attention_backend")
        flashinfer = legacy_flashinfer if "qsa_attention_backend" not in options else requested == "flashinfer"
        if flashinfer:
            # FlashInfer shares the compact selection semantics. Keep its kernel
            # outside the architecture while preserving the original bindings.
            options["qsa_attention_backend"] = "compact"
        changed_qsa = (paged_cache != legacy_paged or flashinfer != legacy_flashinfer
                       or any(getattr(model_config, k) != v for k, v in options.items()))
        model_config = replace(model_config, **options)
        validate_qsa_options(model_config)
    saved_dtype = model_config.compute_dtype
    if phase == "train" and saved_dtype == "float16":
        raise CheckpointCompatibilityError("Legacy FP16 checkpoints are read-only; start a new FP32 or BF16 training run")
    saved_policy = meta_data.get("precision_policy")
    if precision_policy is None:
        if phase == "train" and isinstance(saved_policy, dict):
            precision_policy = resolve_precision_policy(
                device, saved_policy.get("compute_dtype", saved_dtype),
                strict_fp32=bool(saved_policy.get("strict_fp32", False)),
                fp32_matmul_mode=saved_policy.get(
                    "fp32_matmul_mode", "tf32" if saved_policy.get("tf32_enabled") else "strict"),
                cpu_bf16=isinstance(meta_data.get("cpu_execution"), dict),
            )
        elif phase == "train" and saved_dtype is not None:
            precision_policy = resolve_precision_policy(device, saved_dtype)
        else:
            precision_policy = resolve_precision_policy(device, "auto" if phase == "train" else None)
    apply_precision_policy(precision_policy)
    if flashinfer:
        from nanochat.attention.flashinfer_qsa import require_flashinfer, validate_flashinfer_execution
        validate_flashinfer_execution(device, precision_policy.dtype)
        require_flashinfer()
    if (phase == "train" and saved_dtype is not None
            and saved_dtype != precision_policy.dtype_name and not allow_precision_change):
        raise _checkpoint_error(checkpoint_dir, step, "compute dtype conflicts with training resume")
    if (phase == "train" and isinstance(saved_policy, dict) and not allow_precision_change
            and (saved_policy.get("strict_fp32") != precision_policy.strict_fp32
                 or saved_policy.get("tf32_enabled") != precision_policy.tf32_enabled
                 or saved_policy.get("fp32_matmul_mode", precision_policy.fp32_matmul_mode)
                 != precision_policy.fp32_matmul_mode)):
        raise _checkpoint_error(checkpoint_dir, step, "FP32/TF32 policy conflicts with training resume")
    model_config.compute_dtype = precision_policy.dtype_name
    if saved_dtype == "float16":
        model_data = {
            k: v.to(precision_policy.dtype) if v.dtype == torch.float16 else v
            for k, v in model_data.items()
        }
    if precision_policy.dtype == torch.float32:
        # CPU and strict-FP32 execution require full precision for stored BF16 weights.
        model_data = {
            k: v.float() if v.dtype == torch.bfloat16 else v
            for k, v in model_data.items()
        }
    log0(f"Building model with config: {meta_data['model_config']}")
    with torch.device("meta"):
        model = GPT(model_config)
    if flashinfer:
        from nanochat.attention.qsa import QwenSparseAttention
        model.inference_qsa_backend = "flashinfer"
        for block in model.transformer.h:
            if isinstance(block.attn, QwenSparseAttention):
                block.attn.inference_qsa_backend = "flashinfer"
    if legacy_paged or legacy_flashinfer:
        log0(f"Migrated QSA runtime from verified model config v{meta_data['model_config_schema_version']} "
             f"(paged={legacy_paged}, flashinfer={legacy_flashinfer}, phase={phase})")
    if phase == "eval" and model_config.qsa_budget is not None:
        from nanochat.attention.config import QSA_DEFAULTS
        model.inference_qsa_paged_cache = paged_cache
        effective = {k: getattr(model_config, k) for k in QSA_DEFAULTS}
        if flashinfer:
            effective["qsa_attention_backend"] = "flashinfer"
        meta_data = {**meta_data, "effective_qsa": effective, "inference_cache": {"qsa_paged_cache": paged_cache}}
    if expert_group is not None:
        from nanochat.training_routes.parallel import partition_experts
        partition_experts(model, model_data, expert_group)
        model_data = {k: v.to(device) for k, v in model_data.items()}
    model.load_state_dict(model_data, strict=True, assign=True)
    model.init_rotary_embeddings()
    if phase == "train" and attention_backend is None:
        attention_backend = os.getenv("NANOCHAT_TRAIN_ATTENTION_BACKEND")
    if preserve_sft_backend and attention_backend in (None, "auto"):
        saved_config = (meta_data.get("sft_resume") or {}).get("config") or {}
        attention_backend = saved_config.get("actual_attention_backend")
        packed_attention = bool(saved_config.get("isolate_conversations", packed_attention))
    if preserve_stage_backend and attention_backend in (None, "auto"):
        saved_attention = meta_data.get("stage_resume", {}).get("contract", {}).get("attention", {})
        attention_backend = saved_attention.get("policy", attention_backend)
    if attention_selector is not None and attention_backend in (None, "auto"):
        attention_backend = attention_selector(model.config, model.compute_dtype)
    backend = model.configure_attention_backend(device, attention_backend, packed=packed_attention)
    from nanochat.context_policy import resolve_context_policy
    # Serving limits and validation records must never constrain a training load.
    model.context_policy = resolve_context_policy(model.config, meta_data if phase == "eval" else None)
    if changed_qsa:
        # Existing context evidence records the outer SDPA backend, not the
        # inner sparse kernel. Never extend the original validated envelope.
        model.qsa_execution_overridden = True
        policy = model.context_policy
        model.context_policy = replace(policy, runtime_max_len=min(policy.runtime_max_len, policy.train_context_len),
                                       validated_context_len=None, validation_record=None)
    meta_data["effective_precision_policy"] = precision_policy.as_dict()
    if saved_dtype is not None and saved_dtype != precision_policy.dtype_name:
        meta_data["precision_conversion"] = {
            "checkpoint_compute_dtype": saved_dtype,
            "effective_compute_dtype": precision_policy.dtype_name,
        }
    log0(f"Tokenizer: {json.dumps(tokenizer_artifact_info(tokenizer), ensure_ascii=False)}")
    log0(f"Attention backend: {backend}")
    # Put the model in the right training phase / mode
    if phase == "eval":
        model.eval()
    else:
        model.train()
    return model, tokenizer, meta_data


def _verify_training_execution(directory, step, metadata):
    try:
        validate_training_execution(metadata)
    except ValueError as error:
        raise _checkpoint_error(directory, step, str(error)) from error


def _verify_resume_metadata(directory, step, metadata):
    ranks = metadata["optimizer_ranks"]
    if not ranks:
        raise _checkpoint_error(directory, step, "checkpoint has no optimizer shards for exact resume")
    _check_state_rank_alignment(directory, step, metadata, ranks)
    _verify_training_execution(directory, step, metadata)
    from nanochat.checkpoint_resume import validate_resume_state
    try:
        validate_resume_state(metadata, step, len(ranks))
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, RuntimeError, OverflowError) as error:
        raise _checkpoint_error(directory, step, f"invalid resume state: {error}") from error
    return ranks


def _check_state_rank_alignment(directory, step, metadata, ranks):
    """Reject data-state lists that would be published with the wrong rank set."""
    if not ranks:
        return
    def aligned(state, rank):
        if not isinstance(state, dict) or state.get("rank", rank) != rank:
            return False
        config = state.get("config")
        return (not isinstance(config, dict) or
                (config.get("rank", rank) == rank and config.get("world_size", len(ranks)) == len(ranks)))

    dataloader = metadata.get("dataloader")
    if isinstance(dataloader, dict) and "training_policy" in metadata:
        training = metadata["training_policy"]
        if (not isinstance(training, dict)
                or training.get("target_weighting", "global_valid_token") != "global_valid_token"):
            raise _checkpoint_error(directory, step, "unsupported BASE target weighting for exact resume")
    if isinstance(dataloader, dict) and "loop_state" in metadata:
        try:
            loop = metadata["loop_state"]
            policy = metadata.get("precision_policy") or {}
            if not isinstance(loop, dict) or not isinstance(policy, dict):
                raise ValueError("Invalid BASE loop or precision state")
            validate_base_rng(loop, ranks, requires_cuda=str(policy.get("device", "cpu")).startswith("cuda"))
        except (ValueError, TypeError, RuntimeError, OverflowError) as error:
            raise _checkpoint_error(directory, step, f"invalid BASE RNG snapshot: {error}") from error
    sft_resume = metadata.get("sft_resume")
    rl_resume = metadata.get("rl_resume")
    stage_resume = metadata.get("stage_resume")
    for states in (
        dataloader.get("states") if isinstance(dataloader, dict) else None,
        sft_resume.get("rank_states") if isinstance(sft_resume, dict) else None,
        rl_resume.get("rank_states") if isinstance(rl_resume, dict) else None,
        stage_resume.get("rank_states") if isinstance(stage_resume, dict) else None,
    ):
        if states is None:
            continue
        if (not isinstance(states, list) or len(states) != len(ranks)
                or any(not aligned(state, rank)
                       for rank, state in enumerate(states))):
            raise _checkpoint_error(directory, step, "data state does not match optimizer rank set")
    if isinstance(sft_resume, dict) and sft_resume.get("step") != step:
        raise _checkpoint_error(directory, step, "SFT resume state belongs to a different step")
    if isinstance(rl_resume, dict) and rl_resume.get("step") != step:
        raise _checkpoint_error(directory, step, "RL resume state belongs to a different step")
    if isinstance(stage_resume, dict) and stage_resume.get("completed") != step:
        raise _checkpoint_error(directory, step, "stage resume state belongs to a different step")


def _inspect_resume_shards(directory, step, metadata, *, loaded_rank=None, loaded_shard=None):
    """Inspect each optimizer after a full manifest pass. Do not retain peer tensor storage."""
    from nanochat.checkpoint_resume import validate_optimizer_shard
    for rank in metadata["optimizer_ranks"]:
        shard = (loaded_shard if rank == loaded_rank else
                 _load_optimizer_checkpoint(directory, step, "cpu", rank, True, metadata, mmap=True))
        try:
            validate_optimizer_shard(metadata, shard, rank=rank)
        except (KeyError, IndexError, AttributeError, TypeError, ValueError, RuntimeError, OverflowError) as error:
            raise _checkpoint_error(directory, step, f"invalid optimizer shard for rank {rank}: {error}") from error
        del shard


def _verify_candidate_checkpoint(directory, step, *, purpose, inspect_optimizer=False, verify_all_shards=False,
                                 verify_tokenizer=False):
    metadata = _read_metadata(directory, step)
    if metadata.get("checkpoint_kind") == "diagnostic" and purpose != "diagnostic":
        raise _checkpoint_error(directory, step, "diagnostic checkpoint excluded from automatic selection")
    resume = purpose == "resume"
    if resume:
        _verify_resume_metadata(directory, step, metadata)
    ranks = metadata["optimizer_ranks"]
    if not resume and not verify_all_shards:
        ranks = [0] if inspect_optimizer and 0 in ranks else []
    _verify_manifest_files(directory, step, metadata, optimizer_ranks=ranks)
    _read_model_state(directory, step, metadata, verify_replay=resume)
    snapshot, versions = _verify_bound_tokenizer_snapshot(directory, step, metadata.get("tokenizer"))
    if verify_tokenizer:
        _load_bound_tokenizer(directory, step, snapshot, versions,
                              expected_vocab_size=metadata["model_config"]["vocab_size"])
    if resume:
        _inspect_resume_shards(directory, step, metadata)
    return metadata


def quarantine_rejected_checkpoint(checkpoint_dir, step, *,
                                   reason, fallback_step, fallback_id, run_id):
    """Move a rejected resume boundary aside without overwriting its published files."""
    directory = Path(checkpoint_dir).resolve()
    basename = f"{step:06d}"
    metadata_path = directory / f"meta_{basename}.json"
    quarantine = directory / "quarantine"
    pending = quarantine / f".step_{basename}.pending"
    with FileLock(str(directory / f".step_{basename}.lock")), FileLock(str(directory / ".labels.lock")):
        if not metadata_path.exists() and not metadata_path.is_symlink():
            raise _checkpoint_error(directory, step, "rejected checkpoint changed before quarantine")
        try:
            _verify_candidate_checkpoint(directory, step, purpose="resume")
        except CheckpointCompatibilityError:
            raise
        except CheckpointError:
            pass
        else:
            raise _checkpoint_error(directory, step, "checkpoint is now resumable; refresh the recovery plan")

        if not metadata_path.is_symlink():
            if not metadata_path.is_file():
                raise _checkpoint_error(directory, step, f"unexpected checkpoint member: {metadata_path.name}")
            try:
                raw = json.loads(_read_checkpoint_bytes(metadata_path).decode("utf-8"))
            except (ValueError, UnicodeError):
                raw = None
            identity = raw.get("run_identity") if isinstance(raw, dict) else None
            if isinstance(identity, dict) and identity.get("run_id") not in (None, run_id):
                raise _checkpoint_error(directory, step, "cannot quarantine a different campaign's checkpoint")

        for folder in (quarantine, pending):
            if folder.is_symlink():
                raise _checkpoint_error(directory, step, f"quarantine path is a symbolic link: {folder}")
            folder.mkdir(exist_ok=True)
        # A crash after moving the metadata leaves a complete recoverable archive.
        if (pending / metadata_path.name).exists() or (pending / metadata_path.name).is_symlink():
            pending.rename(quarantine / f"step_{basename}-{uuid4().hex}")
            pending.mkdir()

        labels_path = directory / "labels.json"
        if labels_path.is_symlink():
            raise _checkpoint_error(directory, step, "checkpoint label index is a symbolic link")
        label_bytes = _read_checkpoint_bytes(labels_path) if labels_path.exists() else None
        labels = json.loads(label_bytes.decode("utf-8")) if label_bytes is not None else None
        if labels is not None and (not isinstance(labels, dict) or labels.get("version") != 1):
            raise _checkpoint_error(directory, step, "invalid checkpoint label index")

        files = [
            directory / f"model_{basename}.pt",
            *sorted(directory.glob(f"optim_{basename}_rank*.pt")),
            directory / f"sft_eval_{basename}.json",
        ]
        for source in [*files, metadata_path]:
            if source.exists() and not source.is_file() and not source.is_symlink():
                raise _checkpoint_error(directory, step, f"unexpected checkpoint member: {source.name}")
            dest = pending / source.name
            if ((source.exists() or source.is_symlink()) and (dest.exists() or dest.is_symlink())):
                raise _checkpoint_error(directory, step, f"quarantine already contains {source.name}")

        reason_path = pending / "reason.json"
        if not reason_path.exists():
            _save_bytes(reason_path, json.dumps({
                "step": step, "reason": reason, "run_id": run_id,
                "fallback": {"step": fallback_step, "checkpoint_id": fallback_id},
            }, indent=2).encode("utf-8"))
        if labels is not None:
            affected = [role for role in ("latest", "best", "final")
                        if isinstance(labels.get(role), dict) and labels[role].get("step") == step]
            if affected:
                backup = pending / "labels.json"
                if not backup.exists():
                    _save_bytes(backup, label_bytes)
                for role in affected:
                    del labels[role]
                if "latest" in affected:
                    labels["latest"] = {"step": fallback_step, "checkpoint_id": fallback_id}
                temporary = directory / f".labels-{uuid4().hex}.tmp"
                try:
                    _save_bytes(temporary, json.dumps(labels, sort_keys=True, indent=2).encode("utf-8"))
                    os.replace(temporary, labels_path)
                finally:
                    temporary.unlink(missing_ok=True)

        for source in files:
            if source.exists() or source.is_symlink():
                source.rename(pending / source.name)
        _sync_directory(pending)
        # Removing the live publication last allows the next invocation to
        # continue a partially completed move while holding the same locks.
        metadata_path.rename(pending / metadata_path.name)
        _sync_directory(pending)
        archive = quarantine / f"step_{basename}-{uuid4().hex}"
        pending.rename(archive)
        _sync_directory(quarantine)
        _sync_directory(directory)
        return archive


def export_checkpoint_model_config(checkpoint_dir, step):
    """Build a standalone JSON document from one verified checkpoint selection."""
    metadata = _verify_candidate_checkpoint(Path(checkpoint_dir).resolve(), step, purpose="model")
    return bind_model_config(model_config_from_checkpoint(metadata), allow_legacy_float16=True) | {
        "source_step": step,
        "source_checkpoint_id": metadata.get("checkpoint_id"),
        "source_model_config_verified": "model_config_sha256" in metadata,
    }


def read_checkpoint_summary_data(checkpoint_dir, step):
    """Verify one model checkpoint and read its saved rank-zero rates when available."""
    directory = Path(checkpoint_dir).resolve()
    metadata = _verify_candidate_checkpoint(directory, step, purpose="diagnostic", inspect_optimizer=True)
    groups = None
    if 0 in metadata["optimizer_ranks"]:
        state = _load_optimizer_checkpoint(directory, step, "cpu", 0, True, metadata, mmap=True)
        groups = state.get("param_groups")
    return metadata, groups


def _replace_base_metadata(directory, step, metadata, *, operation):
    temporary = directory / f".meta-{operation}-{step:06d}-{uuid4().hex}.tmp"
    try:
        _save_bytes(temporary, json.dumps(metadata, indent=2, allow_nan=False).encode("utf-8"))
        os.replace(temporary, directory / f"meta_{step:06d}.json")
        _sync_directory(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _base_terminal_tasks(metadata):
    config = metadata["user_config"]
    return {stage for stage, field in (("validation", "eval_every"), ("core", "core_metric_every"),
                                      ("preview", "sample_every")) if config.get(field, -1) > 0}


def base_terminal_step(metadata):
    """A declared packed-epoch limit can end Base before the LR horizon."""
    planned = (metadata.get("training_schedule") or {}).get("num_iterations")
    budget = metadata.get("budget_state") or {}
    if ((metadata.get("user_config") or {}).get("finalize_at_epoch_cap") is True
            and (budget.get("state") or {}).get("reason") == "max_epoch"):
        from nanochat.training_ops.resource_budget import _read_state

        state = _read_state(budget)
        step = metadata["step"]
        if (state["stage"] != "base" or state["pending"] is not None or state["stage_updates"] != step
                or "max_epoch" not in state["config"] or not 0 < step <= planned):
            raise ValueError("Base epoch completion does not match the committed training budget")
        return step
    return planned


def mark_base_epoch_completion(checkpoint_dir, step, checkpoint_id, budget, *, rank, distributed):
    """Bind the epoch stop if the same step was already saved periodically."""
    directory = Path(checkpoint_dir).resolve()
    problem = [None]
    if rank == 0:
        try:
            with FileLock(str(directory / f".step_{step:06d}.lock")):
                metadata = _read_metadata(directory, step)
                if metadata["checkpoint_id"] != checkpoint_id:
                    raise ValueError("Base epoch completion checkpoint identity differs")
                metadata["budget_state"] = budget
                if base_terminal_step(metadata) != step:
                    raise ValueError("Missing Base epoch completion evidence")
                metadata["optimization_run"].update(status="evaluation_pending", updates_complete=True)
                _replace_base_metadata(directory, step, metadata, operation="epoch")
        except Exception as error:
            problem[0] = f"{type(error).__name__}: {error}"
    if distributed:
        dist.broadcast_object_list(problem, src=0)
    if problem[0]:
        raise CheckpointError(f"Base epoch completion could not be bound: {problem[0]}")


def record_base_evaluation(checkpoint_dir, step, *, checkpoint_id, stage, result=None, error=None,
                           rng_states=None):
    """Persist terminal quality progress against the committed training boundary."""
    directory = Path(checkpoint_dir).resolve()
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    problem = [None]
    if not distributed or dist.get_rank() == 0:
        try:
            with FileLock(str(directory / f".step_{step:06d}.lock")):
                metadata = _read_metadata(directory, step)
                optimization = metadata["optimization_run"]
                if (metadata["checkpoint_id"] != checkpoint_id
                        or step != base_terminal_step(metadata)
                        or optimization.get("terminal_work_complete")
                        or stage not in _base_terminal_tasks(metadata)):
                    raise ValueError("evaluation progress does not match the pending Base checkpoint")
                progress = metadata.setdefault("terminal_evaluation", {"results": {}})
                if stage in progress["results"]:
                    raise ValueError(f"Base evaluation stage {stage!r} already committed")
                if error is None:
                    validate_base_rng({**metadata["loop_state"], "torch_rng_states": rng_states},
                                      metadata["optimizer_ranks"], requires_cuda=str(
                                          metadata.get("precision_policy", {}).get("device", "cpu")
                                      ).startswith("cuda"))
                    progress["results"][stage] = result
                    progress["torch_rng_states"] = rng_states
                    progress.pop("failure", None)
                    optimization["status"] = "evaluation_pending"
                else:
                    progress["failure"] = {"stage": stage, "error": error}
                    optimization["status"] = "evaluation_failed"
                _replace_base_metadata(directory, step, metadata, operation="quality")
        except Exception as exc:
            problem[0] = f"{type(exc).__name__}: {exc}"
    if distributed:
        dist.broadcast_object_list(problem, src=0)
    if problem[0]:
        raise CheckpointError(f"Base evaluation progress could not be saved: {problem[0]}")


def finalize_base_checkpoint(checkpoint_dir, step, *, checkpoint_id, evaluation,
                             loop_updates, final_evaluation_complete, budget=None,
                             finalized_by=None, terminal=True, best_validation_metric=None,
                             monitor_state=None):
    """Finish interrupted Base quality work without replacing step files.

    Intermediate steps require explicit opt-in. The
    original checkpoint ID, weights, optimizer, data cursor and provenance stay
    unchanged; publication is atomic and uses the same per-step writer lock.
    """
    directory = Path(checkpoint_dir).resolve()
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if distributed else 0
    problem = [None]
    metadata = None
    if rank == 0:
        try:
            with FileLock(str(directory / f".step_{step:06d}.lock")):
                metadata = _verify_candidate_checkpoint(directory, step, purpose="resume")
                if metadata["checkpoint_id"] != checkpoint_id:
                    raise ValueError("terminal completion checkpoint identity differs")
                total = metadata.get("training_schedule", {}).get("num_iterations")
                if (type(total) is not int or step > total or terminal is not (step == base_terminal_step(metadata))
                        or (not terminal and final_evaluation_complete)
                        or "sft_resume" in metadata or "rl_resume" in metadata):
                    raise ValueError("Base completion does not match the scheduled step")
                allowed_evaluation = {"val_bpb", "validation_data_fingerprint",
                                      "validation_protocol", "validation_details"}
                if not isinstance(evaluation, dict) or set(evaluation) != allowed_evaluation:
                    raise ValueError("terminal completion has invalid evaluation fields")
                json.dumps(evaluation, allow_nan=False)
                json.dumps(budget, allow_nan=False)
                json.dumps(finalized_by, allow_nan=False)
                if (not isinstance(loop_updates, dict)
                        or set(loop_updates) != {"min_val_bpb", "torch_rng_states"}):
                    raise ValueError("terminal completion has invalid loop fields")
                if type(final_evaluation_complete) is not bool:
                    raise ValueError("final_evaluation_complete must be a boolean")
                val_bpb = evaluation["val_bpb"]
                if (val_bpb is not None and
                        (isinstance(val_bpb, bool) or not isinstance(val_bpb, (int, float))
                         or not math.isfinite(val_bpb))):
                    raise ValueError("val_bpb must be finite or absent")
                if final_evaluation_complete and val_bpb is None:
                    raise ValueError("completed final evaluation requires a finite val_bpb")
                minimum = loop_updates["min_val_bpb"]
                if ((minimum is None) != (val_bpb is None)
                        or minimum is not None and (type(minimum) not in (int, float)
                                                     or not math.isfinite(minimum) or minimum > val_bpb)):
                    raise ValueError("invalid minimum validation bpb")
                if monitor_state is not None or "monitor_state" in metadata:
                    from nanochat.training_ops.health import validate_monitor_state
                    prior = metadata["monitor_state"]
                    validate_monitor_state(monitor_state, step, config=prior["config"], protocol=prior["protocol"])
                    if set(monitor_state) != set(prior):
                        raise ValueError("unexpected monitor_state fields")
                rng_states = loop_updates["torch_rng_states"]
                if (not isinstance(rng_states, list)
                        or len(rng_states) != len(metadata["optimizer_ranks"])):
                    raise ValueError("final RNG states do not cover every optimizer rank")
                original_rng = metadata["loop_state"].get("torch_rng_states", [])
                validate_base_rng({**metadata["loop_state"], **loop_updates}, metadata["optimizer_ranks"],
                                  requires_cuda=str((metadata.get("precision_policy") or {}).get(
                                      "device", "cpu")).startswith("cuda"))
                for rank_id, state in enumerate(rng_states):
                    cuda = state["cuda"]
                    expected_cuda = original_rng[rank_id].get("cuda") if rank_id < len(original_rng) else None
                    if ((cuda is None) != (expected_cuda is None)
                            or cuda is not None and (
                                not isinstance(cuda, list) or len(cuda) != len(expected_cuda)
                                or any(type(value) is not int or not 0 <= value <= 255 for value in cuda))):
                        raise ValueError("invalid final CUDA RNG state")
                optimization = metadata.get("optimization_run", {})
                if best_validation_metric is not None:
                    json.dumps(best_validation_metric, allow_nan=False)
                    if (not isinstance(best_validation_metric, dict) or val_bpb is None
                            or best_validation_metric.get("value") != val_bpb or minimum != val_bpb
                            or best_validation_metric.get("name") != "val_bpb"
                            or best_validation_metric.get("direction") != "min"
                            or not isinstance(best_validation_metric.get("protocol"), dict)):
                        raise ValueError("invalid best validation metric")
                completed = (optimization.get("status") == ("complete" if terminal else "in_progress")
                             and optimization.get("terminal_work_complete" if terminal else "quality_work_complete"))
                if not completed:
                    pending = {"signal_stopped", "budget_stopped"}
                    if terminal:
                        pending.update(("evaluation_pending", "evaluation_failed"))
                    if optimization.get("status") not in pending:
                        raise ValueError("completion requires an interrupted or evaluation-pending checkpoint")
                    if terminal and optimization.get("updates_complete") is True:
                        required = _base_terminal_tasks(metadata)
                        results = metadata.get("terminal_evaluation", {}).get("results", {})
                        if (set(results) != required or final_evaluation_complete != ("validation" in required)
                                or (final_evaluation_complete and results["validation"] != evaluation["validation_details"])):
                            raise ValueError("terminal evaluation evidence does not match the Base evaluation plan")
                    metadata = {**metadata, **evaluation, "best_validation_metric": best_validation_metric}
                    if "terminal_evaluation" in metadata:
                        metadata["terminal_evaluation"].pop("torch_rng_states", None)
                        metadata["terminal_evaluation"].pop("failure", None)
                    metadata["loop_state"] = {**metadata["loop_state"], **loop_updates}
                    if monitor_state is not None:
                        metadata["monitor_state"] = monitor_state
                    metadata["optimization_run"] = {
                        **optimization, "status": "complete" if terminal else "in_progress",
                        "updates_complete": terminal,
                        "quality_work_complete": True, "terminal_work_complete": terminal,
                        "final_evaluation_complete": final_evaluation_complete,
                        "eligible_for_full_schedule_ranking": final_evaluation_complete,
                        "budget": budget, "finalized_by": finalized_by,
                    }
                    _replace_base_metadata(directory, step, metadata, operation="finalize")
        except Exception as error:
            problem[0] = f"{type(error).__name__}: {error}"
    if distributed:
        dist.broadcast_object_list(problem, src=0)
    if problem[0]:
        raise CheckpointError(f"Checkpoint terminal completion failed: {problem[0]}")
    return metadata


def publish_checkpoint_labels(checkpoint_dir, step, *, best_metric=None, final=False,
                              require_optimizer=True):
    """Atomically index verified immutable steps without deleting checkpoint files."""
    directory = Path(checkpoint_dir).resolve()
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if distributed else 0
    problem = [None]
    index = [None]
    if rank == 0:
        try:
            with FileLock(str(directory / ".labels.lock")):
                metadata = _verify_candidate_checkpoint(
                    directory, step, purpose="resume" if require_optimizer else "model",
                )
                if final and (source := _checkpoint_family(directory.parent)) is not None:
                    from nanochat.checkpoint_selection import require_completed_checkpoint

                    require_completed_checkpoint(directory, source, step, metadata, require_label=False)
                if best_metric is not None:
                    from nanochat.model_eligibility import require_eligible
                    require_eligible(metadata)
                reference = {"step": step, "checkpoint_id": metadata["checkpoint_id"]}
                path = directory / "labels.json"
                if path.is_symlink():
                    raise ValueError("checkpoint label index symbolic link is not allowed")
                labels = json.loads(_read_checkpoint_bytes(path).decode("utf-8")) if path.exists() else {"version": 1}
                if not isinstance(labels, dict) or labels.get("version") != 1:
                    raise ValueError("invalid checkpoint label index")
                for role in ("latest", "best", "final"):
                    old = labels.get(role)
                    if old is not None and (not isinstance(old, dict)
                                            or type(old.get("step")) is not int
                                            or not isinstance(old.get("checkpoint_id"), str)):
                        raise ValueError(f"invalid {role} checkpoint label")
                old_latest = labels.get("latest")
                if require_optimizer and (old_latest is None or step >= old_latest["step"]):
                    labels["latest"] = reference
                if best_metric is not None:
                    if (not isinstance(best_metric, dict)
                            or best_metric.get("direction") not in {"min", "max"}
                            or not isinstance(best_metric.get("name"), str)
                            or not isinstance(best_metric.get("protocol"), dict)
                            or not isinstance(best_metric.get("value"), (int, float))
                            or not math.isfinite(best_metric["value"])):
                        raise ValueError("invalid best-checkpoint metric")
                    protocol_sha = hashlib.sha256(json.dumps(
                        best_metric["protocol"], sort_keys=True, separators=(",", ":"),
                    ).encode("utf-8")).hexdigest()
                    proposed = {**reference, "name": best_metric["name"],
                                "value": float(best_metric["value"]),
                                "direction": best_metric["direction"],
                                "protocol_sha256": protocol_sha}
                    old_best = labels.get("best")
                    if old_best is not None and (
                        old_best.get("name") != proposed["name"]
                        or old_best.get("direction") != proposed["direction"]
                        or old_best.get("protocol_sha256") != protocol_sha
                    ):
                        raise ValueError("best-checkpoint metric protocol differs from existing label")
                    if (old_best is None or
                            (proposed["value"] < old_best["value"] if proposed["direction"] == "min"
                             else proposed["value"] > old_best["value"])):
                        labels["best"] = proposed
                if final:
                    labels["final"] = reference
                temporary = directory / f".labels-{uuid4().hex}.tmp"
                try:
                    _save_bytes(temporary, json.dumps(labels, sort_keys=True, indent=2).encode("utf-8"))
                    os.replace(temporary, path)
                    _sync_directory(directory)
                finally:
                    temporary.unlink(missing_ok=True)
                index[0] = labels
        except Exception as error:
            problem[0] = f"{type(error).__name__}: {error}"
    if distributed:
        dist.broadcast_object_list(problem, src=0)
        dist.broadcast_object_list(index, src=0)
    if problem[0]:
        raise CheckpointError(f"Checkpoint label publication failed: {problem[0]}")
    return index[0]


def find_last_step(checkpoint_dir, *, purpose="model", return_details=False):
    """Select the newest intact model or exact-resume checkpoint.

    Only file and checkpoint structure failures are eligible for automatic fallback.
    The selected checkpoint's runtime configuration is checked during its load.
    """
    if purpose not in {"model", "resume"}:
        raise ValueError(f"unknown checkpoint purpose: {purpose}")
    directory = Path(checkpoint_dir).resolve()
    steps = sorted((int(match[1]) for name in os.listdir(directory)
                    if (match := re.fullmatch(r"meta_(\d+)\.json", name))), reverse=True)
    if not steps:
        raise FileNotFoundError(f"No published checkpoints found in {directory}")
    rejected = []
    for step in steps:
        try:
            metadata = _verify_candidate_checkpoint(directory, step, purpose=purpose)
            if purpose == "model":
                from nanochat.model_eligibility import EXCLUDED_IDS
                if metadata.get("checkpoint_id") in EXCLUDED_IDS:
                    rejected.append({"step": step, "reason": "diagnostic-only D4"})
                    continue
        except CheckpointCompatibilityError:
            raise
        except CheckpointError as error:
            rejected.append({"step": step, "reason": str(error)})
            logger.warning("Skipping invalid %s checkpoint: %s", purpose, error)
            continue
        if rejected:
            logger.warning("Selected checkpoint %s step %d after rejecting newer steps %s",
                           directory, step, [entry["step"] for entry in rejected])
        return (step, rejected) if return_details else step
    raise CheckpointError(f"No valid {purpose} checkpoints found in {directory}: {rejected}")

# -----------------------------------------------------------------------------
# convenience functions that take into account nanochat's directory structure

def load_model_from_dir(checkpoints_dir, device, phase, model_tag=None, step=None, *, attention_backend=None,
                        precision_policy=None, qsa_overrides=None,
                        allow_precision_change=False, attention_selector=None, preserve_sft_backend=False,
                        source=None, purpose="evaluate", checkpoint_id=None, optimizer_world_size=None,
                        packed_attention=False, expert_group=None):
    from nanochat.checkpoint_selection import resolve_checkpoint

    if source is None:
        source = _checkpoint_family(checkpoints_dir)
    selected = resolve_checkpoint(
        checkpoints_dir, source=source, purpose=purpose, model_tag=model_tag, step=step,
        checkpoint_id=checkpoint_id, optimizer_world_size=optimizer_world_size,
    )
    checkpoint_dir, step = selected.directory, selected.step
    log0(f"Loading model from {checkpoint_dir} with step {step}")
    model, tokenizer, meta_data = build_model(
        checkpoint_dir, step, device, phase, attention_backend=attention_backend,
        precision_policy=precision_policy, allow_precision_change=allow_precision_change,
        **({"packed_attention": True} if packed_attention else {}),
        **({"expert_group": expert_group} if expert_group is not None else {}),
        **({"attention_selector": attention_selector} if attention_selector is not None else {}),
        **({"preserve_sft_backend": True} if preserve_sft_backend else {}),
        **({"qsa_overrides": qsa_overrides} if qsa_overrides else {}),
    )
    if any(meta_data.get(key) != value for key, value in selected.metadata.items()):
        raise _checkpoint_error(checkpoint_dir, step, "checkpoint changed between selection and load")
    meta_data["checkpoint_selection"] = {"purpose": purpose, "selected_step": step,
                                         "checkpoint_id": selected.checkpoint_id}
    return model, tokenizer, meta_data

def load_model(source, *args, **kwargs):
    model_dir = CHECKPOINT_FAMILIES[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    return load_model_from_dir(checkpoints_dir, *args, source=source, **kwargs)
