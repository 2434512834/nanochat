"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import errno
import hashlib
import json
import logging
import os
import pickle
import re
import stat
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
import torch.distributed as dist
from filelock import FileLock

from nanochat.common import get_base_dir
from nanochat.disk_preflight import check_free_space
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer, get_tokenizer
from nanochat.common import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT_VERSION = 2
_FORMAT_FIELDS = {"checkpoint_format_version", "checkpoint_id", "tokenizer", "optimizer_ranks", "checkpoint_manifest"}


class CheckpointError(ValueError):
    """A checkpoint is incomplete or incompatible with the requested model."""


class CheckpointCompatibilityError(CheckpointError):
    """A published checkpoint uses a format this reader cannot interpret."""


def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

def model_config_from_checkpoint(meta_data):
    """Restore the saved architecture, including defaults for older checkpoints."""
    model_config_kwargs = meta_data["model_config"]
    # Old models were trained with full context (no sliding window)
    if "window_pattern" not in model_config_kwargs:
        model_config_kwargs["window_pattern"] = "L"
        log0("Patching missing window_pattern in model config to 'L'")
    if "n_kv_head" not in model_config_kwargs:
        model_config_kwargs["n_kv_head"] = model_config_kwargs["n_head"]
        log0("Patching missing n_kv_head in model config to n_head")
    return GPTConfig(**model_config_kwargs)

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


def _publish_checkpoint(directory, stage, step, checkpoint_id, model_data, meta_data, tokenizer, digest, ranks):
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
        if snapshot_path.read_bytes() != snapshot:
            raise _checkpoint_error(directory, step, f"existing tokenizer snapshot is corrupt: {snapshot_path}")
    else:
        snapshot_stage = stage / snapshot_path.name
        _save_bytes(snapshot_stage, snapshot)
        if snapshot_stage.read_bytes() != snapshot:
            raise _checkpoint_error(directory, step, f"could not verify staged tokenizer snapshot: {snapshot_stage}")
        os.replace(snapshot_stage, snapshot_path)
    _sync_directory(tokenizer_dir)

    _save_torch(stage / model_name, {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_id": checkpoint_id,
        "tokenizer_sha256": digest,
        "model_state_dict": model_data,
    })
    _check_state_rank_alignment(directory, step, meta_data, ranks)
    filenames = _checkpoint_filenames(step, ranks)
    manifest = {"version": 2, "files": [_file_record(stage / name) for name in filenames]}
    metadata = {
        **meta_data,
        "step": step,
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_id": checkpoint_id,
        "tokenizer": {"sha256": digest, "versions": tokenizer.get_encoding_versions()},
        "optimizer_ranks": ranks,
        "checkpoint_manifest": manifest,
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
            _check_vocab_size(directory, step, meta_data, tokenizer)
            digest = tokenizer_sha256(tokenizer)
            if optimizer_data is not None:
                _save_torch(stage / _optimizer_filename(step, rank), {
                    "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
                    "checkpoint_id": checkpoint_id,
                    "rank": rank,
                    "optimizer_state_dict": optimizer_data,
                })
            status = (digest, None)
        except Exception as error:
            shard_error = error
            status = (None, str(error))
        statuses = [status] if not distributed else [None] * world_size
        if distributed:
            dist.all_gather_object(statuses, status)
        for shard_rank, (_, problem) in enumerate(statuses):
            if problem is not None:
                raise _checkpoint_error(directory, step, f"rank {shard_rank} could not save: {problem}") from shard_error
        if len({fingerprint for fingerprint, _ in statuses}) != 1:
            raise _checkpoint_error(directory, step, "tokenizer fingerprints differ across ranks")

        publication = [None]
        publication_error = None
        if rank == 0:
            try:
                _publish_checkpoint(directory, stage, step, checkpoint_id, model_data, meta_data, tokenizer, digest, ranks)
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
    return metadata


def _read_torch(path, device, directory, step):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError) as error:
        raise _checkpoint_error(directory, step, f"cannot load {path.name}: {error}") from error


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
        snapshot = snapshot_path.read_bytes()
    except (OSError, ValueError) as error:
        raise _checkpoint_error(directory, step, f"cannot read tokenizer snapshot {snapshot_path}: {error}") from error
    actual = hashlib.sha256(snapshot).hexdigest()
    if actual != digest:
        raise _checkpoint_error(directory, step, f"tokenizer snapshot SHA-256 mismatch: expected {digest}, got {actual}")
    return snapshot, versions


def _load_bound_tokenizer(directory, step, binding):
    snapshot, versions = _verify_bound_tokenizer_snapshot(directory, step, binding)
    try:
        return RustBPETokenizer.from_snapshot_bytes(snapshot, versions=versions)
    except (TypeError, ValueError) as error:
        raise _checkpoint_error(directory, step, f"invalid tokenizer snapshot: {error}") from error


def _load_legacy_tokenizer(directory, step, meta_data, allow_unverified_tokenizer, *, tokenizer_dir=None):
    dataloader = meta_data.get("dataloader")
    has_digest = isinstance(dataloader, dict) and "tokenizer_sha256" in dataloader
    if not has_digest and not allow_unverified_tokenizer:
        raise _checkpoint_error(
            directory, step,
            "legacy checkpoint has no tokenizer fingerprint. For inference or evaluation with the original "
            "tokenizer, explicitly pass --allow-unverified-tokenizer",
        )
    try:
        tokenizer = get_tokenizer() if tokenizer_dir is None else RustBPETokenizer.from_directory(tokenizer_dir)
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


def _load_optimizer_checkpoint(directory, step, device, rank, required, meta_data):
    optimizer_path = directory / _optimizer_filename(step, rank)
    if "checkpoint_id" in meta_data:
        if rank not in meta_data["optimizer_ranks"]:
            if required:
                raise _checkpoint_error(directory, step, f"no optimizer shard was saved for rank {rank}")
            return None
        data = _read_torch(optimizer_path, device, directory, step)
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
    if meta_data.get("checkpoint_format_version") != 2:
        logger.warning("Checkpoint %s step %d has no file-content SHA-256 manifest", directory, step)
    return _load_optimizer_checkpoint(directory, step, device, rank, required, meta_data)


def migrate_legacy_checkpoint(source_dir, step, target_dir, *, tokenizer_dir=None,
                              trust_legacy_tokenizer=False, model_only=False):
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
    if not has_digest and (not trust_legacy_tokenizer or tokenizer_dir is None):
        raise _checkpoint_error(
            source, step, "migration without a saved tokenizer fingerprint requires "
            "--tokenizer-dir and --trust-legacy-tokenizer",
        )
    tokenizer, _ = _load_legacy_tokenizer(
        source, step, metadata, trust_legacy_tokenizer, tokenizer_dir=tokenizer_dir,
    )
    _check_vocab_size(source, step, metadata, tokenizer)
    digest = tokenizer_sha256(tokenizer)

    model_name = f"model_{step:06d}.pt"
    weights = _read_torch(source / model_name, "cpu", source, step)
    envelope_fields = {"checkpoint_format_version", "tokenizer_sha256", "model_state_dict"}
    if not isinstance(weights, dict) or envelope_fields.intersection(weights):
        raise _checkpoint_error(source, step, "migration requires a legacy model state dict")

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
            _publish_checkpoint(target, stage, step, checkpoint_id, weights, metadata, tokenizer, digest, ranks)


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
        tokenizer = _load_bound_tokenizer(directory, step, meta_data.get("tokenizer"))
        verified = True
    else:
        tokenizer, verified = _load_legacy_tokenizer(directory, step, meta_data, allow_unverified_tokenizer)
    _check_vocab_size(directory, step, meta_data, tokenizer)

    model_data = _read_torch(directory / f"model_{step:06d}.pt", device, directory, step)
    if not isinstance(model_data, dict):
        raise _checkpoint_error(directory, step, "model file must contain a state dict")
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
    elif {"checkpoint_format_version", "tokenizer_sha256", "model_state_dict"}.intersection(model_data):
        raise _checkpoint_error(directory, step, "model weights require versioned checkpoint metadata")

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
                     checkpoint_file_integrity=integrity)
    return model_data, optimizer_data, meta_data, tokenizer


def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0, *,
                    allow_unverified_tokenizer=False):
    model_data, optimizer_data, meta_data, _ = load_checkpoint_with_tokenizer(
        checkpoint_dir, step, device, load_optimizer, rank, allow_unverified_tokenizer=allow_unverified_tokenizer,
    )
    return model_data, optimizer_data, meta_data


def build_model(checkpoint_dir, step, device, phase, *, attention_backend=None, allow_unverified_tokenizer=False):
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
    if device.type in {"cpu", "mps"}:
        # Convert bfloat16 tensors to float for CPU inference
        model_data = {
            k: v.float() if v.dtype == torch.bfloat16 else v
            for k, v in model_data.items()
        }
    # Hack: fix torch compile issue, which prepends all keys with _orig_mod.
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    model_config = model_config_from_checkpoint(meta_data)
    log0(f"Building model with config: {meta_data['model_config']}")
    _patch_missing_keys(model_data, model_config, device)
    with torch.device("meta"):
        model = GPT(model_config)
    model.load_state_dict(model_data, strict=True, assign=True)
    model.init_rotary_embeddings()
    backend = model.configure_attention_backend(device, attention_backend)
    from nanochat.context_policy import resolve_context_policy
    model.context_policy = resolve_context_policy(model.config, meta_data)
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
    if not any(isinstance(states, list) and len(states) == len(ranks)
               and all(isinstance(state, dict) for state in states)
               for states in (data_states, rank_states)):
        raise _checkpoint_error(directory, step, "resume data state does not cover every optimizer rank")
    if isinstance(sft_resume, dict) and sft_resume.get("step") != step:
        raise _checkpoint_error(directory, step, "SFT resume state belongs to a different step")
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
    for states in (
        dataloader.get("states") if isinstance(dataloader, dict) else None,
        sft_resume.get("rank_states") if isinstance(sft_resume, dict) else None,
    ):
        if states is None:
            continue
        if (not isinstance(states, list) or len(states) != len(ranks)
                or any(not aligned(state, rank)
                       for rank, state in enumerate(states))):
            raise _checkpoint_error(directory, step, "data state does not match optimizer rank set")
    if isinstance(sft_resume, dict) and sft_resume.get("step") != step:
        raise _checkpoint_error(directory, step, "SFT resume state belongs to a different step")


def _verify_v1_or_legacy_files(directory, step, metadata, *, require_optimizer):
    model_path = directory / f"model_{step:06d}.pt"
    if model_path.is_symlink():
        raise _checkpoint_error(directory, step, "model weights symbolic link is not allowed")
    model_data = _read_torch(model_path, "cpu", directory, step)
    if not isinstance(model_data, dict):
        raise _checkpoint_error(directory, step, "model file must contain a state dict")
    if "checkpoint_id" in metadata:
        binding = metadata.get("tokenizer")
        tokenizer_digest = binding.get("sha256") if isinstance(binding, dict) else None
        if (model_data.get("checkpoint_format_version") != 1
                or model_data.get("checkpoint_id") != metadata["checkpoint_id"]
                or model_data.get("tokenizer_sha256") != tokenizer_digest
                or not isinstance(model_data.get("model_state_dict"), dict)):
            raise _checkpoint_error(directory, step, "v1 model weights do not match checkpoint metadata")
    elif {"checkpoint_format_version", "tokenizer_sha256", "model_state_dict"}.intersection(model_data):
        raise _checkpoint_error(directory, step, "model weights require versioned checkpoint metadata")
    del model_data
    if require_optimizer:
        for rank in _verify_resume_metadata(directory, step, metadata):
            optimizer_path = directory / _optimizer_filename(step, rank)
            if optimizer_path.is_symlink():
                raise _checkpoint_error(directory, step, f"optimizer shard for rank {rank} symbolic link is not allowed")
            _load_optimizer_checkpoint(directory, step, "cpu", rank, True, metadata)


def _verify_candidate_checkpoint(directory, step, *, purpose):
    metadata = _read_metadata(directory, step)
    resume = purpose == "resume"
    if resume:
        _verify_resume_metadata(directory, step, metadata)
    if metadata.get("checkpoint_format_version") == 2:
        _verify_manifest_files(directory, step, metadata,
                               optimizer_ranks=metadata["optimizer_ranks"] if resume else [])
    else:
        _verify_v1_or_legacy_files(directory, step, metadata, require_optimizer=resume)
    if "checkpoint_format_version" in metadata:
        _verify_bound_tokenizer_snapshot(directory, step, metadata.get("tokenizer"))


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
                        allow_unverified_tokenizer=False):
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
    )
    if automatic:
        meta_data["checkpoint_selection"] = {
            "mode": "latest_valid_model", "selected_step": step, "rejected_newer_steps": rejected,
        }
    return model, tokenizer, meta_data

def load_model(source, *args, **kwargs):
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    return load_model_from_dir(checkpoints_dir, *args, **kwargs)

def load_optimizer_state(source, device, rank, model_tag=None, step=None):
    """Load just the optimizer shard for a given rank, without re-loading the model."""
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    if model_tag is None:
        model_tag = find_largest_model(checkpoints_dir)
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        step = find_last_step(checkpoint_dir, purpose="resume")
    return load_optimizer_checkpoint(checkpoint_dir, step, device, rank, required=False)
