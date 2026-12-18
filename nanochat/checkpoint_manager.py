"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import errno
import hashlib
import json
import logging
import math
import os
import pickle
import re
import shutil
import stat
import time
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
import torch.distributed as dist
from filelock import FileLock

from nanochat.common import apply_precision_policy, get_base_dir, resolve_precision_policy
from nanochat.dataset import BASE_VALIDATION_PROTOCOL, LEGACY_BASE_VALIDATION_PROTOCOLS
from nanochat.disk_preflight import check_free_space, target_filesystem
from nanochat.gpt import GPT
from nanochat.model_config import MODEL_CONFIG_BINDING_FIELDS, bind_model_config, parse_model_config
from nanochat.tokenizer import (
    RustBPETokenizer, UnapprovedTokenizerPattern, get_tokenizer, read_tokenizer_snapshot,
)
from nanochat.common import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT_VERSION = 2
CHECKPOINT_FAMILIES = {
    "base": "base_checkpoints", "cpt": "cpt_checkpoints", "sft": "chatsft_checkpoints",
    "distill": "distill_checkpoints", "dpo": "chatdpo_checkpoints", "rl": "chatrl_checkpoints",
}
_CHECKPOINT_FAMILIES = set(CHECKPOINT_FAMILIES.values())
_FORMAT_FIELDS = {"checkpoint_format_version", "checkpoint_id", "tokenizer", "optimizer_ranks", "checkpoint_manifest"}
_MODEL_ENVELOPE_FIELDS = {"checkpoint_format_version", "tokenizer_sha256", "model_state_dict", "model_config_sha256"}


class CheckpointError(ValueError):
    """A checkpoint is incomplete or incompatible with the requested model."""


class CheckpointCompatibilityError(CheckpointError):
    """A published checkpoint uses a format this reader cannot interpret."""


def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

def model_config_from_checkpoint(meta_data):
    """Restore the saved architecture, including defaults for older checkpoints."""
    return parse_model_config(meta_data, require_digest=True)

def _patch_missing_keys(model_data, model_config, device):
    """Add default values for new parameters that may be missing in old checkpoints."""
    n_layer = model_config.n_layer
    # resid_lambdas defaults to 1.0 (identity scaling)
    if "resid_lambdas" not in model_data:
        model_data["resid_lambdas"] = torch.ones(n_layer, device=device)
        log0(f"Patching missing resid_lambdas in model data to 1.0")
    # x0_lambdas defaults to 0.0 (disabled)
    if "x0_lambdas" not in model_data:
        model_data["x0_lambdas"] = torch.zeros(n_layer, device=device)
        log0(f"Patching missing x0_lambdas in model data to 0.0")

@lru_cache(maxsize=8)
def tokenizer_sha256(tokenizer):
    return hashlib.sha256(tokenizer.to_snapshot_bytes()).hexdigest()


def _optimizer_filename(step, rank):
    return f"optim_{step:06d}_rank{rank:d}.pt"


def _checkpoint_filenames(step, ranks):
    return [f"model_{step:06d}.pt", *(_optimizer_filename(step, rank) for rank in ranks)]


def _file_record(path):
    """Hash a regular checkpoint file without following a final symlink."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        file_stat = os.fstat(stream.fileno())
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"checkpoint entry is not a regular file: {path}")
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
    if metadata.get("checkpoint_format_version") != 2:
        return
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


def _publish_checkpoint(directory, stage, step, checkpoint_id, model_data, meta_data,
                        tokenizer, digest, ranks, model_binding):
    model_name = f"model_{step:06d}.pt"
    meta_name = f"meta_{step:06d}.json"
    tokenizer_dir = _check_tokenizer_directory(directory, step)
    tokenizer_dir.mkdir(exist_ok=True)
    _check_tokenizer_directory(directory, step)
    snapshot_path = tokenizer_dir / f"{digest}.json"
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

    _save_torch(stage / model_name, {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_id": checkpoint_id,
        "tokenizer_sha256": digest,
        "model_config_sha256": model_binding["model_config_sha256"],
        "model_state_dict": model_data,
    })
    _check_state_rank_alignment(directory, step, meta_data, ranks)
    filenames = _checkpoint_filenames(step, ranks)
    manifest = {"version": 2, "files": [_file_record(stage / name) for name in filenames]}
    metadata = {
        **meta_data,
        **model_binding,
        "step": step,
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_id": checkpoint_id,
        "tokenizer": {"sha256": digest, "versions": tokenizer.get_encoding_versions()},
        "optimizer_ranks": ranks,
        "checkpoint_manifest": manifest,
        "checkpoint_saved_wall_time": time.time(),
    }
    _save_bytes(stage / meta_name, json.dumps(metadata, indent=2).encode("utf-8"))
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
    if not tokenizer_verified:
        raise _checkpoint_error(directory, step, "cannot save a verified binding with an unverified legacy tokenizer")
    # Model-only saves are called by rank zero, including during distributed RL.
    distributed = optimizer_data is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if rank != (dist.get_rank() if distributed else 0):
        raise _checkpoint_error(directory, step, f"unexpected saving rank {rank}")
    world_size = dist.get_world_size() if distributed else 1
    ranks = list(range(world_size)) if optimizer_data is not None else []

    with ExitStack() as resources:
        preparation = [None]
        preparation_error = None
        if rank == 0:
            try:
                directory.mkdir(parents=True, exist_ok=True)
                resources.enter_context(FileLock(str(directory / f".step_{step:06d}.lock")))
                if (directory / f"meta_{step:06d}.json").exists():
                    raise ValueError("already published")
                stage = resources.enter_context(TemporaryDirectory(prefix=f".step_{step:06d}-", dir=directory))
                preparation[0] = (stage, uuid4().hex, None)
            except Exception as error:
                preparation_error = error
                preparation[0] = (None, None, str(error))
        if distributed:
            dist.broadcast_object_list(preparation, src=0)
        stage_path, checkpoint_id, problem = preparation[0]
        if problem is not None:
            raise _checkpoint_error(directory, step, problem) from preparation_error
        stage = Path(stage_path)

        estimate_error = None
        try:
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
                check_free_space(directory, sum(size for size, _ in estimates),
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
            model_binding = bind_model_config(model_config_from_checkpoint(meta_data))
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


def _check_vocab_size(directory, step, meta_data, tokenizer):
    config = meta_data.get("model_config")
    vocab_size = config.get("vocab_size") if isinstance(config, dict) else None
    if type(vocab_size) is not int or vocab_size != tokenizer.get_vocab_size():
        raise _checkpoint_error(
            directory, step,
            f"tokenizer vocab size {tokenizer.get_vocab_size()} does not match model vocab size {vocab_size}",
        )


def _read_metadata(directory, step):
    try:
        metadata_path = directory / f"meta_{step:06d}.json"
        if metadata_path.is_symlink():
            raise ValueError("checkpoint metadata symbolic link is not allowed")
        def no_duplicate_keys(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError(f"duplicate metadata key: {key}")
                obj[key] = value
            return obj

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8"),
            object_pairs_hook=no_duplicate_keys,
        )
    except (OSError, ValueError) as error:
        raise _checkpoint_error(directory, step, f"cannot read checkpoint metadata: {error}") from error
    if not isinstance(metadata, dict):
        raise _checkpoint_error(directory, step, "metadata must be a JSON object")
    from nanochat.chat_protocol import checkpoint_chat_protocol
    try:
        checkpoint_chat_protocol(metadata)
    except ValueError as error:
        raise _checkpoint_error(directory, step, str(error)) from error
    if _FORMAT_FIELDS.intersection(metadata):
        version = metadata.get("checkpoint_format_version")
        if type(version) is int and version not in {1, 2}:
            raise CheckpointCompatibilityError(
                f"Checkpoint {directory} step {step}: unsupported checkpoint metadata version {version!r}"
            )
        if type(version) is not int:
            raise _checkpoint_error(directory, step, f"missing or invalid checkpoint metadata version {version!r}")
        checkpoint_id = metadata.get("checkpoint_id")
        if not isinstance(checkpoint_id, str) or not re.fullmatch(r"[0-9a-f]{32}", checkpoint_id):
            raise _checkpoint_error(directory, step, "invalid checkpoint ID")
        if type(metadata.get("step")) is not int or metadata["step"] != step:
            raise _checkpoint_error(directory, step, "metadata step does not match the requested step")
        ranks = metadata.get("optimizer_ranks")
        if not isinstance(ranks, list) or any(type(rank) is not int for rank in ranks) or ranks != list(range(len(ranks))):
            raise _checkpoint_error(directory, step, "invalid optimizer rank list")
        if version == 2:
            _manifest_schema(directory, step, metadata)
        elif "checkpoint_manifest" in metadata:
            raise _checkpoint_error(directory, step, "v1 checkpoint cannot contain a v2 manifest")
    if MODEL_CONFIG_BINDING_FIELDS.intersection(metadata):
        try:
            if "checkpoint_format_version" not in metadata:
                raise ValueError("model config binding requires versioned weights")
            model_config_from_checkpoint(metadata)
        except ValueError as error:
            raise CheckpointCompatibilityError(
                f"Checkpoint {directory} step {step}: {error}"
            ) from error
    return metadata


def _read_torch(path, device, directory, step, *, mmap=False):
    try:
        options = {"mmap": True} if mmap else {}
        return torch.load(path, map_location=device, weights_only=True, **options)
    except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError) as error:
        raise _checkpoint_error(directory, step, f"cannot load {path.name}: {error}") from error


def _verify_model_config_envelope(directory, step, metadata, model_data):
    field = "model_config_sha256"
    if field not in model_data and field not in metadata:
        return False
    actual = model_data.get(field)
    if not isinstance(actual, str) or actual != metadata.get(field):
        raise CheckpointCompatibilityError(
            f"Checkpoint {directory} step {step}: model config SHA-256 binding differs between weights and metadata"
        )
    return True


def _verify_v2_model_config_envelope(directory, step, metadata):
    # Only the envelope is needed during candidate selection and separate
    # optimizer loads. Map its archive without materializing model tensors.
    model_data = _read_torch(directory / f"model_{step:06d}.pt", "cpu", directory, step, mmap=True)
    if not isinstance(model_data, dict):
        raise _checkpoint_error(directory, step, "model file must contain a state dict")
    _verify_model_config_envelope(directory, step, metadata, model_data)
    if (model_data.get("checkpoint_format_version") != 2
            or model_data.get("checkpoint_id") != metadata["checkpoint_id"]
            or not isinstance(model_data.get("model_state_dict"), dict)):
        raise _checkpoint_error(directory, step, "model weights do not match the checkpoint metadata")
    binding = metadata.get("tokenizer")
    if not isinstance(binding, dict) or model_data.get("tokenizer_sha256") != binding.get("sha256"):
        raise _checkpoint_error(directory, step, "model tokenizer SHA-256 binding differs between weights and metadata")


def _verify_bound_tokenizer_snapshot(directory, step, binding):
    digest = binding.get("sha256") if isinstance(binding, dict) else None
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise _checkpoint_error(directory, step, "missing or invalid tokenizer fingerprint")
    versions = binding.get("versions", {})
    if not isinstance(versions, dict) or any(not isinstance(version, str) for version in versions.values()):
        raise _checkpoint_error(directory, step, "invalid tokenizer version metadata")
    snapshot_path = _check_tokenizer_directory(directory, step) / f"{digest}.json"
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


def _load_bound_tokenizer(directory, step, snapshot, versions, *, expected_vocab_size,
                          allow_legacy_pattern=False):
    try:
        return RustBPETokenizer.from_snapshot_bytes(
            snapshot, versions=versions, expected_vocab_size=expected_vocab_size,
            allow_legacy_pattern=allow_legacy_pattern,
        )
    except UnapprovedTokenizerPattern:
        raise
    except (TypeError, ValueError) as error:
        raise _checkpoint_error(directory, step, f"invalid tokenizer snapshot: {error}") from error


def _load_legacy_tokenizer(directory, step, meta_data, allow_unverified_tokenizer, *, tokenizer_dir=None,
                           trust_local_pickle=False, tokenizer_sha=None):
    dataloader = meta_data.get("dataloader")
    has_digest = isinstance(dataloader, dict) and "tokenizer_sha256" in dataloader
    if not has_digest and not allow_unverified_tokenizer:
        raise _checkpoint_error(
            directory, step,
            "legacy checkpoint has no tokenizer fingerprint. For inference or evaluation with the original "
            "tokenizer, explicitly pass --allow-unverified-tokenizer",
        )
    if has_digest and not trust_local_pickle:
        raise _checkpoint_error(
            directory, step, "legacy tokenizer fingerprint requires the original trusted tokenizer.pkl. "
            "Migrate with scripts.migrate_checkpoint_tokenizer --tokenizer-dir --trust-local-pickle",
        )
    try:
        if trust_local_pickle:
            tokenizer = RustBPETokenizer.from_trusted_legacy_directory(tokenizer_dir)
        else:
            tokenizer = (get_tokenizer() if tokenizer_dir is None else
                         RustBPETokenizer.from_directory(tokenizer_dir, expected_sha256=tokenizer_sha))
    except (OSError, ValueError, EOFError, pickle.UnpicklingError) as error:
        raise _checkpoint_error(directory, step, f"cannot load legacy tokenizer: {error}") from error
    if has_digest:
        expected = dataloader["tokenizer_sha256"]
        actual = hashlib.sha256(pickle.dumps(tokenizer.enc, protocol=4)).hexdigest()
        if actual != expected:
            raise _checkpoint_error(directory, step, f"legacy tokenizer SHA-256 mismatch: expected {expected}, got {actual}")
    elif int(os.environ.get("RANK", 0)) == 0:
        logger.warning("Using an unverified legacy tokenizer for checkpoint %s step %s", directory, step)
    return tokenizer, has_digest


def _load_optimizer_checkpoint(directory, step, device, rank, required, meta_data, *, mmap=False):
    optimizer_path = directory / _optimizer_filename(step, rank)
    if "checkpoint_id" in meta_data:
        if rank not in meta_data["optimizer_ranks"]:
            if required:
                raise _checkpoint_error(directory, step, f"no optimizer shard was saved for rank {rank}")
            return None
        data = _read_torch(optimizer_path, device, directory, step, mmap=mmap)
        if (not isinstance(data, dict) or data.get("checkpoint_format_version") != meta_data["checkpoint_format_version"]
                or data.get("checkpoint_id") != meta_data["checkpoint_id"] or data.get("rank") != rank
                or not isinstance(data.get("optimizer_state_dict"), dict)):
            raise _checkpoint_error(directory, step, f"optimizer shard for rank {rank} does not match the checkpoint")
        optimizer_data = data["optimizer_state_dict"]
    else:
        if not required and not optimizer_path.exists():
            log0(f"Optimizer checkpoint not found: {optimizer_path}")
            return None
        optimizer_data = _read_torch(optimizer_path, device, directory, step)
        if isinstance(optimizer_data, dict) and "checkpoint_format_version" in optimizer_data:
            raise _checkpoint_error(directory, step, "optimizer shard requires versioned checkpoint metadata")
    log0(f"Loaded optimizer state from: {optimizer_path}")
    return optimizer_data


def load_optimizer_checkpoint(checkpoint_dir, step, device, rank=0, *, required=True):
    """Load the optimizer shard once the selected checkpoint has been validated."""
    directory = Path(checkpoint_dir).resolve()
    meta_data = _read_metadata(directory, step)
    ranks = meta_data.get("optimizer_ranks", [])
    _check_state_rank_alignment(directory, step, meta_data, ranks)
    verify_ranks = ranks if required else ([rank] if rank in ranks else [])
    _verify_manifest_files(directory, step, meta_data, optimizer_ranks=verify_ranks)
    if meta_data.get("checkpoint_format_version") == 2:
        _verify_v2_model_config_envelope(directory, step, meta_data)
    else:
        if meta_data.get("checkpoint_format_version") == 1:
            _verify_v1_or_legacy_files(directory, step, meta_data, require_optimizer=False)
        logger.warning("Checkpoint %s step %d has no file-content SHA-256 manifest", directory, step)
    return _load_optimizer_checkpoint(directory, step, device, rank, required, meta_data)


def migrate_legacy_checkpoint(source_dir, step, target_dir, *, tokenizer_dir=None,
                              trust_legacy_tokenizer=False, trust_local_pickle=False,
                              tokenizer_sha=None, model_only=False):
    """Bind a legacy checkpoint to its original tokenizer in another directory."""
    source = Path(source_dir).resolve()
    target = Path(target_dir).resolve()
    if source == target:
        raise _checkpoint_error(target, step, "migration requires a different target directory")

    metadata = _read_metadata(source, step)
    if "checkpoint_format_version" in metadata:
        raise _checkpoint_error(source, step, "checkpoint already has a tokenizer binding")
    if "step" in metadata and metadata["step"] != step:
        raise _checkpoint_error(source, step, "metadata step does not match the requested step")
    dataloader = metadata.get("dataloader")
    has_digest = isinstance(dataloader, dict) and "tokenizer_sha256" in dataloader
    if trust_local_pickle and (tokenizer_dir is None or tokenizer_sha is not None):
        raise _checkpoint_error(source, step, "--trust-local-pickle requires --tokenizer-dir and cannot verify a JSON snapshot SHA")
    if not has_digest and (not trust_legacy_tokenizer or tokenizer_dir is None):
        raise _checkpoint_error(
            source, step, "migration without a saved tokenizer fingerprint requires "
            "--tokenizer-dir and --trust-legacy-tokenizer",
        )
    tokenizer, _ = _load_legacy_tokenizer(
        source, step, metadata, trust_legacy_tokenizer, tokenizer_dir=tokenizer_dir,
        trust_local_pickle=trust_local_pickle, tokenizer_sha=tokenizer_sha,
    )
    _check_vocab_size(source, step, metadata, tokenizer)
    if trust_local_pickle:
        tokenizer = RustBPETokenizer.from_snapshot_bytes(
            tokenizer.to_snapshot_bytes(), versions=tokenizer.get_encoding_versions(),
            expected_vocab_size=tokenizer.get_vocab_size(), allow_legacy_pattern=True,
        )
    digest = tokenizer_sha256(tokenizer)

    model_name = f"model_{step:06d}.pt"
    weights = _read_torch(source / model_name, "cpu", source, step)
    if not isinstance(weights, dict) or _MODEL_ENVELOPE_FIELDS.intersection(weights):
        raise _checkpoint_error(source, step, "migration requires a legacy model state dict")
    model_binding = bind_model_config(model_config_from_checkpoint(metadata))

    ranks = []
    if not model_only:
        for shard in source.glob(f"optim_{step:06d}_rank*.pt"):
            match = re.fullmatch(rf"optim_{step:06d}_rank(0|[1-9]\d*)\.pt", shard.name)
            if match:
                ranks.append(int(match[1]))
        ranks.sort()
        dataloader_states = dataloader.get("states") if isinstance(dataloader, dict) else None
        expected_count = len(dataloader_states) if isinstance(dataloader_states, list) else len(ranks)
        if ranks != list(range(expected_count)):
            raise _checkpoint_error(source, step, "legacy optimizer shards are incomplete. Use --model-only for inference.")

    target.mkdir(parents=True, exist_ok=True)
    metadata["tokenizer_migration"] = "legacy_sha256" if has_digest else "operator_confirmed_original"
    with FileLock(str(target / f".step_{step:06d}.lock")):
        step_files = (target / f"meta_{step:06d}.json", target / model_name)
        if any(map(os.path.lexists, step_files)) or any(target.glob(f"optim_{step:06d}_rank*.pt")):
            raise _checkpoint_error(target, step, "target step already exists")
        with TemporaryDirectory(prefix=f".step_{step:06d}-", dir=target) as stage_path:
            stage = Path(stage_path)
            checkpoint_id = uuid4().hex
            for rank in ranks:
                optimizer = _load_optimizer_checkpoint(source, step, "cpu", rank, True, metadata)
                if not isinstance(optimizer, dict):
                    raise _checkpoint_error(source, step, f"invalid legacy optimizer state for rank {rank}")
                _save_torch(stage / _optimizer_filename(step, rank), {
                    "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
                    "checkpoint_id": checkpoint_id,
                    "rank": rank,
                    "optimizer_state_dict": optimizer,
                })
                del optimizer
            _publish_checkpoint(target, stage, step, checkpoint_id, weights, metadata,
                                tokenizer, digest, ranks, model_binding)


def load_checkpoint_with_tokenizer(checkpoint_dir, step, device, load_optimizer=False, rank=0, *,
                                   allow_unverified_tokenizer=False):
    directory = Path(checkpoint_dir).resolve()
    meta_data = _read_metadata(directory, step)
    if load_optimizer:
        _check_state_rank_alignment(directory, step, meta_data, meta_data.get("optimizer_ranks", []))
    _verify_manifest_files(directory, step, meta_data,
                           optimizer_ranks=meta_data.get("optimizer_ranks", []) if load_optimizer else [])
    is_bound = "checkpoint_format_version" in meta_data
    if is_bound:
        config = meta_data.get("model_config")
        expected_vocab_size = config.get("vocab_size") if isinstance(config, dict) else None
        if type(expected_vocab_size) is not int or expected_vocab_size <= 0:
            raise _checkpoint_error(directory, step, "missing or invalid model vocabulary size")
        snapshot, versions = _verify_bound_tokenizer_snapshot(directory, step, meta_data.get("tokenizer"))
        try:
            tokenizer = _load_bound_tokenizer(directory, step, snapshot, versions,
                                              expected_vocab_size=expected_vocab_size)
        except UnapprovedTokenizerPattern:
            # Compatibility patterns may only be constructed once the actual
            # model envelope independently confirms the same tokenizer SHA.
            tokenizer = None
        verified = True
    else:
        tokenizer, verified = _load_legacy_tokenizer(directory, step, meta_data, allow_unverified_tokenizer)
    if tokenizer is not None:
        _check_vocab_size(directory, step, meta_data, tokenizer)

    model_data = _read_torch(directory / f"model_{step:06d}.pt", device, directory, step)
    if not isinstance(model_data, dict):
        raise _checkpoint_error(directory, step, "model file must contain a state dict")
    model_config_verified = _verify_model_config_envelope(directory, step, meta_data, model_data)
    if is_bound:
        if (model_data.get("checkpoint_format_version") != meta_data["checkpoint_format_version"]
                or model_data.get("checkpoint_id") != meta_data["checkpoint_id"]):
            raise _checkpoint_error(directory, step, "model weights do not match the checkpoint metadata")
        expected = meta_data["tokenizer"]["sha256"]
        actual = model_data.get("tokenizer_sha256")
        if actual != expected:
            raise _checkpoint_error(directory, step, f"model tokenizer SHA-256 mismatch: expected {expected}, got {actual}")
        model_data = model_data.get("model_state_dict")
        if not isinstance(model_data, dict):
            raise _checkpoint_error(directory, step, "invalid model state dict")
        if tokenizer is None:
            tokenizer = _load_bound_tokenizer(directory, step, snapshot, versions,
                                              expected_vocab_size=expected_vocab_size, allow_legacy_pattern=True)
            _check_vocab_size(directory, step, meta_data, tokenizer)
    elif _MODEL_ENVELOPE_FIELDS.intersection(model_data):
        raise _checkpoint_error(directory, step, "model weights require versioned checkpoint metadata")

    if not model_config_verified:
        try:
            model_config_from_checkpoint(meta_data)
        except ValueError as error:
            raise CheckpointCompatibilityError(f"Checkpoint {directory} step {step}: {error}") from error
        logger.warning("Checkpoint %s step %d has no verified model config binding", directory, step)

    optimizer_data = None
    if load_optimizer:
        if not verified:
            raise _checkpoint_error(directory, step, "cannot restore optimizer with an unverified legacy tokenizer")
        optimizer_data = _load_optimizer_checkpoint(directory, step, device, rank, True, meta_data)
    version = meta_data.get("checkpoint_format_version")
    integrity = ("sha256_model_and_optimizer" if load_optimizer else "sha256_model") if version == 2 else "no_file_content_hash"
    if version != 2:
        logger.warning("Checkpoint %s step %d has no file-content SHA-256 manifest", directory, step)
    meta_data.update(step=step, checkpoint_dir=str(directory), tokenizer_verified=verified,
                     model_config_verified=model_config_verified, checkpoint_file_integrity=integrity)
    return model_data, optimizer_data, meta_data, tokenizer


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0, *,
                    allow_unverified_tokenizer=False):
    model_data, optimizer_data, meta_data, _ = load_checkpoint_with_tokenizer(
        checkpoint_dir, step, device, load_optimizer, rank, allow_unverified_tokenizer=allow_unverified_tokenizer,
    )
    return model_data, optimizer_data, meta_data


def build_model(checkpoint_dir, step, device, phase, *, attention_backend=None,
                allow_unverified_tokenizer=False, precision_policy=None,
                allow_precision_change=False):
    """
    A bunch of repetitive code to build a model from a given checkpoint.
    Returns:
    - base model - uncompiled, not wrapped in DDP
    - tokenizer
    - meta data saved during base model training
    """
    assert phase in ["train", "eval"], f"Invalid phase: {phase}"
    model_data, _, meta_data, tokenizer = load_checkpoint_with_tokenizer(
        checkpoint_dir, step, device, allow_unverified_tokenizer=allow_unverified_tokenizer and phase == "eval",
    )
    model_config = model_config_from_checkpoint(meta_data)
    saved_dtype = model_config.compute_dtype
    saved_policy = meta_data.get("precision_policy")
    if precision_policy is None:
        if phase == "train" and isinstance(saved_policy, dict):
            precision_policy = resolve_precision_policy(
                device, saved_policy.get("compute_dtype", saved_dtype),
                strict_fp32=bool(saved_policy.get("strict_fp32", False)),
            )
        elif phase == "train" and saved_dtype is not None:
            precision_policy = resolve_precision_policy(device, saved_dtype)
        else:
            precision_policy = resolve_precision_policy(device)
    apply_precision_policy(precision_policy)
    if (phase == "train" and saved_dtype is not None
            and saved_dtype != precision_policy.dtype_name and not allow_precision_change):
        raise _checkpoint_error(checkpoint_dir, step, "compute dtype conflicts with training resume")
    if (phase == "train" and isinstance(saved_policy, dict) and not allow_precision_change
            and (saved_policy.get("strict_fp32") != precision_policy.strict_fp32
                 or saved_policy.get("tf32_enabled") != precision_policy.tf32_enabled)):
        raise _checkpoint_error(checkpoint_dir, step, "FP32/TF32 policy conflicts with training resume")
    model_config.compute_dtype = precision_policy.dtype_name
    if precision_policy.dtype == torch.float32:
        # CPU and strict-FP32 execution require full precision for stored BF16 weights.
        model_data = {
            k: v.float() if v.dtype in {torch.bfloat16, torch.float16} else v
            for k, v in model_data.items()
        }
    # Hack: fix torch compile issue, which prepends all keys with _orig_mod.
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    log0(f"Building model with config: {meta_data['model_config']}")
    _patch_missing_keys(model_data, model_config, device)
    with torch.device("meta"):
        model = GPT(model_config)
    model.load_state_dict(model_data, strict=True, assign=True)
    model.init_rotary_embeddings()
    backend = model.configure_attention_backend(device, attention_backend)
    from nanochat.context_policy import resolve_context_policy
    model.context_policy = resolve_context_policy(model.config, meta_data)
    meta_data["effective_precision_policy"] = precision_policy.as_dict()
    if saved_dtype is not None and saved_dtype != precision_policy.dtype_name:
        meta_data["precision_conversion"] = {
            "checkpoint_compute_dtype": saved_dtype,
            "effective_compute_dtype": precision_policy.dtype_name,
        }
    log0(f"Attention backend: {backend}")
    # Put the model in the right training phase / mode
    if phase == "eval":
        model.eval()
    else:
        model.train()
    return model, tokenizer, meta_data


def find_largest_model(checkpoints_dir):
    # attempt to guess the model tag: take the biggest model available
    model_tags = [f for f in os.listdir(checkpoints_dir) if os.path.isdir(os.path.join(checkpoints_dir, f))]
    if not model_tags:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir}")
    # 1) normally all model tags are of the form d<number>, try that first:
    candidates = []
    for model_tag in model_tags:
        match = re.match(r"d(\d+)", model_tag)
        if match:
            model_depth = int(match.group(1))
            candidates.append((model_depth, model_tag))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    # 2) if that failed, take the most recently updated model:
    model_tags.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoints_dir, x)), reverse=True)
    return model_tags[0]


def _verify_resume_metadata(directory, step, metadata):
    ranks = metadata.get("optimizer_ranks")
    if ranks is None:
        legacy_states = metadata.get("dataloader", {}).get("states") if isinstance(metadata.get("dataloader"), dict) else None
        ranks = list(range(len(legacy_states))) if isinstance(legacy_states, list) else []
    if not ranks:
        raise _checkpoint_error(directory, step, "checkpoint has no optimizer shards for exact resume")
    data_states = metadata.get("dataloader", {}).get("states") if isinstance(metadata.get("dataloader"), dict) else None
    sft_resume = metadata.get("sft_resume")
    rank_states = sft_resume.get("rank_states") if isinstance(sft_resume, dict) else None
    rl_resume = metadata.get("rl_resume")
    rl_rank_states = rl_resume.get("rank_states") if isinstance(rl_resume, dict) else None
    stage_resume = metadata.get("stage_resume")
    stage_rank_states = stage_resume.get("rank_states") if isinstance(stage_resume, dict) else None
    if not any(isinstance(states, list) and len(states) == len(ranks)
               and all(isinstance(state, dict) for state in states)
               for states in (data_states, rank_states, rl_rank_states, stage_rank_states)):
        raise _checkpoint_error(directory, step, "resume data state does not cover every optimizer rank")
    if isinstance(sft_resume, dict) and sft_resume.get("step") != step:
        raise _checkpoint_error(directory, step, "SFT resume state belongs to a different step")
    if isinstance(rl_resume, dict) and rl_resume.get("step") != step:
        raise _checkpoint_error(directory, step, "RL resume state belongs to a different step")
    _check_state_rank_alignment(directory, step, metadata, ranks)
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


def _verify_v1_or_legacy_files(directory, step, metadata, *, require_optimizer):
    model_path = directory / f"model_{step:06d}.pt"
    if model_path.is_symlink():
        raise _checkpoint_error(directory, step, "model weights symbolic link is not allowed")
    model_data = _read_torch(model_path, "cpu", directory, step)
    if not isinstance(model_data, dict):
        raise _checkpoint_error(directory, step, "model file must contain a state dict")
    _verify_model_config_envelope(directory, step, metadata, model_data)
    if "checkpoint_id" in metadata:
        binding = metadata.get("tokenizer")
        tokenizer_digest = binding.get("sha256") if isinstance(binding, dict) else None
        if (model_data.get("checkpoint_format_version") != 1
                or model_data.get("checkpoint_id") != metadata["checkpoint_id"]
                or model_data.get("tokenizer_sha256") != tokenizer_digest
                or not isinstance(model_data.get("model_state_dict"), dict)):
            raise _checkpoint_error(directory, step, "v1 model weights do not match checkpoint metadata")
    elif _MODEL_ENVELOPE_FIELDS.intersection(model_data):
        raise _checkpoint_error(directory, step, "model weights require versioned checkpoint metadata")
    del model_data
    if require_optimizer:
        for rank in _verify_resume_metadata(directory, step, metadata):
            optimizer_path = directory / _optimizer_filename(step, rank)
            if optimizer_path.is_symlink():
                raise _checkpoint_error(directory, step, f"optimizer shard for rank {rank} symbolic link is not allowed")
            _load_optimizer_checkpoint(directory, step, "cpu", rank, True, metadata)


def _verify_candidate_checkpoint(directory, step, *, purpose, inspect_optimizer=False):
    metadata = _read_metadata(directory, step)
    resume = purpose == "resume"
    if resume:
        _verify_resume_metadata(directory, step, metadata)
    if metadata.get("checkpoint_format_version") == 2:
        ranks = metadata["optimizer_ranks"]
        if not resume:
            ranks = [0] if inspect_optimizer and 0 in ranks else []
        _verify_manifest_files(directory, step, metadata, optimizer_ranks=ranks)
        _verify_v2_model_config_envelope(directory, step, metadata)
    else:
        _verify_v1_or_legacy_files(directory, step, metadata, require_optimizer=resume)
    if "checkpoint_format_version" in metadata:
        _verify_bound_tokenizer_snapshot(directory, step, metadata.get("tokenizer"))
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
            try:
                raw = json.loads(metadata_path.read_text(encoding="utf-8"))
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
        labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else None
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
                    _save_bytes(backup, labels_path.read_bytes())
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
    return bind_model_config(model_config_from_checkpoint(metadata)) | {
        "source_step": step,
        "source_checkpoint_id": metadata.get("checkpoint_id"),
        "source_model_config_verified": "model_config_sha256" in metadata,
    }


def read_checkpoint_summary_data(checkpoint_dir, step):
    """Verify one model checkpoint and read its saved rank-zero rates when available."""
    directory = Path(checkpoint_dir).resolve()
    metadata = _verify_candidate_checkpoint(directory, step, purpose="model", inspect_optimizer=True)
    groups = None
    if metadata.get("checkpoint_format_version") == 2 and 0 in metadata["optimizer_ranks"]:
        state = _load_optimizer_checkpoint(directory, step, "cpu", 0, True, metadata, mmap=True)
        groups = state.get("param_groups")
    return metadata, groups


def finalize_base_checkpoint(checkpoint_dir, step, *, checkpoint_id, evaluation,
                             loop_updates, final_evaluation_complete, budget=None,
                             finalized_by=None):
    """Finish interrupted terminal quality work without replacing step files.

    Only the final Base step can receive these restricted annotations. The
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
                if (metadata.get("checkpoint_format_version") != 2
                        or metadata.get("checkpoint_id") != checkpoint_id):
                    raise ValueError("terminal completion checkpoint identity differs")
                if (metadata.get("training_schedule", {}).get("num_iterations") != step
                        or "sft_resume" in metadata or "rl_resume" in metadata):
                    raise ValueError("terminal completion requires the final Base step")
                allowed_evaluation = {"val_bpb", "validation_data_fingerprint",
                                      "validation_protocol", "validation_details"}
                if not isinstance(evaluation, dict) or set(evaluation) != allowed_evaluation:
                    raise ValueError("terminal completion has invalid evaluation fields")
                # Existing disabled-validation checkpoints can contain an
                # infinite minimum loss, but new evaluation annotations must
                # still be ordinary finite JSON values.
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
                if (isinstance(minimum, bool) or not isinstance(minimum, (int, float))
                        or math.isnan(minimum) or minimum == -math.inf
                        or final_evaluation_complete and not math.isfinite(minimum)):
                    raise ValueError("invalid minimum validation bpb")
                rng_states = loop_updates["torch_rng_states"]
                if (not isinstance(rng_states, list)
                        or len(rng_states) != len(metadata["optimizer_ranks"])):
                    raise ValueError("final RNG states do not cover every optimizer rank")
                original_rng = metadata["loop_state"].get("torch_rng_states", [])
                for rank_id, state in enumerate(rng_states):
                    if not isinstance(state, dict) or set(state) != {"cpu", "cuda"}:
                        raise ValueError("invalid final RNG state")
                    cpu = state["cpu"]
                    if (not isinstance(cpu, list) or not cpu
                            or any(type(value) is not int or not 0 <= value <= 255 for value in cpu)):
                        raise ValueError("invalid final CPU RNG state")
                    torch.Generator(device="cpu").set_state(torch.tensor(cpu, dtype=torch.uint8))
                    cuda = state["cuda"]
                    expected_cuda = original_rng[rank_id].get("cuda") if rank_id < len(original_rng) else None
                    if ((cuda is None) != (expected_cuda is None)
                            or cuda is not None and (
                                not isinstance(cuda, list) or len(cuda) != len(expected_cuda)
                                or any(type(value) is not int or not 0 <= value <= 255 for value in cuda))):
                        raise ValueError("invalid final CUDA RNG state")
                optimization = metadata.get("optimization_run", {})
                completed = optimization.get("status") == "complete" and optimization.get("terminal_work_complete")
                if not completed:
                    if optimization.get("status") not in ("signal_stopped", "budget_stopped"):
                        raise ValueError("terminal completion requires an interrupted checkpoint")
                    metadata = {**metadata, **evaluation}
                    metadata["loop_state"] = {**metadata["loop_state"], **loop_updates}
                    metadata["optimization_run"] = {
                        **optimization, "status": "complete", "terminal_work_complete": True,
                        "final_evaluation_complete": final_evaluation_complete,
                        "eligible_for_full_schedule_ranking": final_evaluation_complete,
                        "budget": budget, "finalized_by": finalized_by,
                    }
                    temporary = directory / f".meta-finalize-{step:06d}-{uuid4().hex}.tmp"
                    try:
                        _save_bytes(temporary, json.dumps(metadata, indent=2).encode("utf-8"))
                        os.replace(temporary, directory / f"meta_{step:06d}.json")
                        _sync_directory(directory)
                    finally:
                        temporary.unlink(missing_ok=True)
        except Exception as error:
            problem[0] = f"{type(error).__name__}: {error}"
    if distributed:
        dist.broadcast_object_list(problem, src=0)
    if problem[0]:
        raise CheckpointError(f"Checkpoint terminal completion failed: {problem[0]}")
    return metadata


def _upgrades_base_validation_label(directory, metadata, old_best, best_metric):
    """Recover if a checkpoint migrated the validation protocol before its label."""
    if (best_metric["protocol"].get("validation_protocol") != BASE_VALIDATION_PROTOCOL
            or metadata.get("validation_protocol") != BASE_VALIDATION_PROTOCOL
            or best_metric["name"] != "val_bpb" or old_best.get("name") != "val_bpb"
            or best_metric["direction"] != "min" or old_best.get("direction") != "min"
            or old_best["step"] >= metadata["step"]):
        return False
    previous = _read_metadata(directory, old_best["step"])
    previous_run = (previous.get("run_identity") or {}).get("run_id")
    current_run = (metadata.get("run_identity") or {}).get("run_id")
    return (previous.get("checkpoint_id") == old_best["checkpoint_id"]
            and previous.get("validation_protocol") in LEGACY_BASE_VALIDATION_PROTOCOLS
            and (previous_run is None or previous_run == current_run))


def publish_checkpoint_labels(checkpoint_dir, step, *, best_metric=None, final=False,
                              require_optimizer=True, replace_best_protocol=False):
    """Atomically index verified immutable steps without deleting checkpoint files."""
    directory = Path(checkpoint_dir).resolve()
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if distributed else 0
    problem = [None]
    index = [None]
    if rank == 0:
        try:
            with FileLock(str(directory / ".labels.lock")):
                _verify_candidate_checkpoint(
                    directory, step, purpose="resume" if require_optimizer else "model",
                )
                metadata = _read_metadata(directory, step)
                reference = {"step": step, "checkpoint_id": metadata["checkpoint_id"]}
                path = directory / "labels.json"
                if path.is_symlink():
                    raise ValueError("checkpoint label index symbolic link is not allowed")
                labels = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"version": 1}
                if not isinstance(labels, dict) or labels.get("version") != 1:
                    raise ValueError("invalid checkpoint label index")
                for role in ("latest", "best", "final"):
                    old = labels.get(role)
                    if old is not None and (not isinstance(old, dict)
                                            or type(old.get("step")) is not int
                                            or not isinstance(old.get("checkpoint_id"), str)):
                        raise ValueError(f"invalid {role} checkpoint label")
                old_latest = labels.get("latest")
                if old_latest is None or step >= old_latest["step"]:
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
                        if not (replace_best_protocol or _upgrades_base_validation_label(
                                directory, metadata, old_best, best_metric)):
                            raise ValueError("best-checkpoint metric protocol differs from existing label")
                        old_best = None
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


def plan_checkpoint_retention(checkpoint_dir, *, run_root, keep_recent=2,
                              future_versions=0, future_version_bytes=None,
                              reserve_bytes=64 * 1024 * 1024):
    """Read-only retention and capacity plan for one checkpoint series.

    References are searched throughout ``run_root``. The plan never deletes
    files; callers must not treat references outside that scope as discovered.
    """
    for name, value in (("keep_recent", keep_recent), ("future_versions", future_versions),
                        ("reserve_bytes", reserve_bytes)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if future_version_bytes is not None and (type(future_version_bytes) is not int
                                             or future_version_bytes <= 0):
        raise ValueError("future_version_bytes must be a positive integer")
    directory = Path(checkpoint_dir).resolve(strict=True)
    scope = Path(run_root).resolve(strict=True)
    if not directory.is_dir() or not directory.is_relative_to(scope):
        raise ValueError("checkpoint_dir must be a directory within run_root")
    if Path(checkpoint_dir).is_symlink() or Path(run_root).is_symlink():
        raise CheckpointError("retention paths must not be symbolic links")

    def reference_ids(value, *, sources_only=False):
        if isinstance(value, dict):
            for key, item in value.items():
                if ((key == "source_checkpoint_id" or
                     (key == "checkpoint_id" and not sources_only))
                        and isinstance(item, str)):
                    yield item
                yield from reference_ids(item, sources_only=sources_only)
        elif isinstance(value, list):
            for item in value:
                yield from reference_ids(item, sources_only=sources_only)

    # A malformed JSON record could hide a downstream reference. Fail closed.
    referenced = set()
    for path in scope.rglob("*.json"):
        if "tokenizers" in path.relative_to(scope).parts:
            continue
        if path.is_relative_to(directory / "quarantine") or any(
                parent.name == "quarantine" and parent.parent.parent.name in _CHECKPOINT_FAMILIES
                for parent in path.parents if parent.is_relative_to(scope)):
            continue  # Rejected snapshots can contain unreadable metadata and stale references.
        if path.is_symlink():
            raise CheckpointError(f"reference file is a symbolic link: {path}")
        if path.parent == directory and re.fullmatch(r"meta_\d+\.json", path.name):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise CheckpointError(f"cannot inspect retention reference {path}: {error}") from error
        referenced.update(reference_ids(data, sources_only=bool(re.fullmatch(r"meta_\d+\.json", path.name))))

    labels_path = directory / "labels.json"
    if labels_path.is_file():
        if labels_path.is_symlink():
            raise CheckpointError("checkpoint labels are a symbolic link")
        try:
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise CheckpointError(f"cannot read checkpoint labels: {error}") from error
        if not isinstance(labels, dict) or labels.get("version") != 1:
            raise CheckpointError("checkpoint labels have an invalid schema")
        referenced.update(reference_ids(labels))

    entries = []
    for path in directory.glob("meta_*.json"):
        match = re.fullmatch(r"meta_(\d+)\.json", path.name)
        if not match:
            raise CheckpointError(f"unexpected checkpoint metadata filename: {path.name}")
        step = int(match[1])
        metadata = _read_metadata(directory, step)
        if metadata.get("checkpoint_format_version") != 2:
            raise CheckpointError("retention planning requires v2 checkpoint manifests")
        names = [path.name, *(_checkpoint_filenames(step, metadata["optimizer_ranks"]))]
        size = 0
        for name in names:
            member = directory / name
            if member.is_symlink() or not member.is_file():
                raise CheckpointError(f"checkpoint member is missing or unsafe: {member}")
            size += member.stat().st_size
        try:
            _verify_candidate_checkpoint(directory, step, purpose="resume")
            valid = True
        except CheckpointError:
            valid = False
        entries.append({"step": step, "checkpoint_id": metadata["checkpoint_id"],
                        "bytes": size, "valid_resume": valid})
    if not entries:
        raise FileNotFoundError(f"no published checkpoints in {directory}")

    entries.sort(key=lambda row: row["step"])
    newest = {row["step"] for row in entries[-max(keep_recent, 1):]}
    # The campaign reads the first SFT metadata to verify which Base checkpoint
    # started the run. Later SFT saves can name an SFT checkpoint as their source.
    campaign_sft = (directory.parent.name == "chatsft_checkpoints"
                    and (directory.parent.parent / "run_manifest.json").is_file())
    source_step = entries[0]["step"] if campaign_sft else None
    for row in entries:
        reasons = []
        if row["step"] in newest:
            reasons.append("recent")
        if row["step"] == source_step:
            reasons.append("sft_base_source")
        if row["checkpoint_id"] in referenced:
            reasons.append("referenced")
        if not row["valid_resume"]:
            reasons.append("not_verified_resumable")
        row["retained_reasons"] = reasons
        row["eligible_for_manual_cleanup"] = not reasons
    snapshot_bytes = sum(path.stat().st_size for path in (directory / "tokenizers").glob("*.json")
                         if path.is_file() and not path.is_symlink())
    existing_bytes = snapshot_bytes + sum(row["bytes"] for row in entries)
    eligible_bytes = sum(row["bytes"] for row in entries if row["eligible_for_manual_cleanup"])
    estimated_version_bytes = (future_version_bytes if future_version_bytes is not None
                               else int(max(row["bytes"] for row in entries) * 1.25)
                                    + 16 * 1024 * 1024)
    free_bytes = shutil.disk_usage(target_filesystem(directory)).free
    future_bytes = future_versions * estimated_version_bytes
    return {
        "checkpoint_dir": str(directory), "reference_scope": str(scope),
        "entries": entries, "existing_bytes": existing_bytes,
        "eligible_bytes": eligible_bytes,
        "retained_bytes": existing_bytes - eligible_bytes,
        "tokenizer_snapshot_bytes": snapshot_bytes,
        "future_versions": future_versions,
        "estimated_version_bytes": estimated_version_bytes,
        "future_bytes": future_bytes, "reserve_bytes": reserve_bytes,
        "filesystem_free_bytes": free_bytes,
        "fits_without_cleanup": free_bytes >= future_bytes + reserve_bytes,
        "fits_after_manual_cleanup": free_bytes + eligible_bytes >= future_bytes + reserve_bytes,
        "dry_run": True,
    }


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
            _verify_candidate_checkpoint(directory, step, purpose=purpose)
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
                        allow_unverified_tokenizer=False, precision_policy=None,
                        allow_precision_change=False):
    if model_tag is None:
        # guess the model tag by defaulting to the largest model
        model_tag = find_largest_model(checkpoints_dir)
        log0(f"No model tag provided, guessing model tag: {model_tag}")
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    automatic = step is None
    rejected = []
    if step is None:
        # guess the step by defaulting to the last step
        step, rejected = find_last_step(checkpoint_dir, purpose="model", return_details=True)
    assert step is not None, f"No checkpoints found in {checkpoint_dir}"
    # build the model
    log0(f"Loading model from {checkpoint_dir} with step {step}")
    model, tokenizer, meta_data = build_model(
        checkpoint_dir, step, device, phase, attention_backend=attention_backend,
        allow_unverified_tokenizer=allow_unverified_tokenizer,
        precision_policy=precision_policy, allow_precision_change=allow_precision_change,
    )
    if automatic:
        meta_data["checkpoint_selection"] = {
            "mode": "latest_valid_model", "selected_step": step, "rejected_newer_steps": rejected,
        }
    return model, tokenizer, meta_data

def load_model(source, *args, **kwargs):
    model_dir = CHECKPOINT_FAMILIES[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    return load_model_from_dir(checkpoints_dir, *args, **kwargs)

def load_optimizer_state(source, device, rank, model_tag=None, step=None):
    """Load just the optimizer shard for a given rank, without re-loading the model."""
    model_dir = CHECKPOINT_FAMILIES[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    if model_tag is None:
        model_tag = find_largest_model(checkpoints_dir)
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        step = find_last_step(checkpoint_dir, purpose="resume")
    return load_optimizer_checkpoint(checkpoint_dir, step, device, rank, required=False)
