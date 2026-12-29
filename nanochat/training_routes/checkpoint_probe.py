"""Optional stage I/O round trip. Never load the probe into the running optimizer or model."""
from contextlib import contextmanager
import hashlib
import json
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from nanochat.checkpoint_manager import load_checkpoint_with_tokenizer, save_checkpoint, tokenizer_sha256
from nanochat.checkpoint_resume import validate_optimizer_shard, validate_resume_state


@contextmanager
def _phase(group, name):
    """Finish local work on all ranks before cleanup or the next training collective."""
    failure = None
    try:
        yield
    except Exception as exc:
        if group.size == 1:
            raise
        failure = f"rank {group.rank}: {type(exc).__name__}: {exc}"
    if group.size > 1:
        failures = [None] * group.size
        dist.all_gather_object(failures, failure)
        if any(failures):
            raise ValueError(f"Checkpoint preflight {name} failed: " + "; ".join(filter(None, failures)))


def _compare(saved, original, path):
    """Compare one CPU-mapped tensor at a time, including rank-local RNG and masters."""
    if torch.is_tensor(original):
        if (torch.is_tensor(saved) and saved.shape == original.shape and saved.dtype == original.dtype
                and torch.equal(saved, original.detach().cpu())):
            return
    elif isinstance(original, dict):
        if isinstance(saved, dict) and saved.keys() == original.keys():
            for key, value in original.items():
                _compare(saved[key], value, f"{path}.{key}")
            return
    elif isinstance(original, (list, tuple)):
        if type(saved) is type(original) and len(saved) == len(original):
            for i, value in enumerate(original):
                _compare(saved[i], value, f"{path}[{i}]")
            return
    elif type(saved) is type(original) and saved == original:
        return
    raise ValueError(f"Checkpoint preflight read-back mismatch at {path}")


def _read_back(directory, step, weights, state, metadata, tokenizer, group):
    model, shard, restored, tok = load_checkpoint_with_tokenizer(
        directory, step, torch.device("cpu"), load_optimizer=True, rank=group.rank, mmap=True)
    if restored.get("checkpoint_kind") != "diagnostic":
        raise ValueError("Expected an isolated diagnostic checkpoint")
    validate_resume_state(restored, step, group.size)
    validate_optimizer_shard(restored, shard, rank=group.rank)
    if restored["stage_resume"] != json.loads(json.dumps(metadata["stage_resume"], allow_nan=False)):
        raise ValueError("Stage resume contract changed during checkpoint preflight")
    # Do not pin the temporary tokenizer in the process-wide fingerprint cache.
    if hashlib.sha256(tok.to_snapshot_bytes()).hexdigest() != tokenizer_sha256(tokenizer):
        raise ValueError("Tokenizer changed during checkpoint preflight")
    # Rank zero holds the canonical weights when experts are sharded.
    if group.rank == 0:
        _compare(model, weights, "model")
    _compare(shard, state, "optimizer")


@torch.no_grad()
def probe_stage_checkpoint(output_dir, step, weights, state, metadata, tokenizer, group):
    """Use the real filesystem and publication protocol in a private disposable child directory."""
    temporary = None
    location = [None]
    try:
        with _phase(group, "setup"):
            if group.rank == 0:
                temporary = TemporaryDirectory(dir=output_dir, prefix=".stage-io-")
                location[0] = temporary.name
        if group.size > 1:
            dist.broadcast_object_list(location, src=0)
        with _phase(group, "I/O"):
            # Keep the requested disk policy. A leftover directory after a machine
            # crash must also be excluded from automatic checkpoint selection.
            policy = {**metadata.get("checkpoint_policy", {"persistent": False}), "kind": "diagnostic"}
            save_checkpoint(location[0], step, weights, state, {**metadata, "checkpoint_policy": policy},
                            rank=group.rank, tokenizer=tokenizer)
            _read_back(location[0], step, weights, state, metadata, tokenizer, group)
    finally:
        with _phase(group, "cleanup"):
            if temporary is not None:
                temporary.cleanup()
