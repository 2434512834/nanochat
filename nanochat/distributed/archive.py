"""Lossless offline PyTorch DCP transport of an immutable BASE resume boundary.

Use a trusted shared Linux filesystem. IO rank count and training rank count
are independent. This module never transforms training ownership or RNG state.
"""

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from nanochat.checkpoint_manager import (
    _file_record, _sync_directory, _verify_candidate_checkpoint,
)


FORMAT = "nanochat-base-byte-dcp-v1"
WINDOW = 128 << 20
_NAME = re.compile(r"(?:model_[0-9]+\.pt|optim_[0-9]+_rank[0-9]+\.pt|meta_[0-9]+\.json"
                   r"|tokenizers/[0-9a-f]{64}\.json|budget_ledger\.json)")


def _root(action):
    result = [None, None]
    if dist.get_rank() == 0:
        try:
            result[0] = action()
        except Exception as exc:
            result[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(result, src=0)
    if result[1]:
        raise RuntimeError(result[1])
    return result[0]


def _local(action):
    # All workers must reach the next DCP collective or fail together.
    error = None
    try:
        action()
    except Exception as exc:
        error = f"rank {dist.get_rank()} {type(exc).__name__}: {exc}"
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"DCP local IO failed: {errors}")


def _record(path):
    info = _file_record(path)
    return {"size": info["size"], "sha256": info["sha256"]}


def _inventory(root, step):
    meta = _verify_candidate_checkpoint(root, step, purpose="resume")
    if not all(key in meta for key in ("training_schedule", "training_policy", "loop_state", "dataloader")):
        raise ValueError("expected a complete BASE training boundary")
    options = meta["user_config"]
    if (options.get("exposure_audit_dir") or options.get("continual_config")
            or meta["training_policy"].get("exposure_audit")):
        raise ValueError("external exposure databases and continual state require a separate coordinated snapshot")
    ranks = meta["optimizer_ranks"]
    topology = meta.get("parallel")
    if not ranks or (topology and topology["data_parallel"] != len(ranks)):
        raise ValueError("optimizer rank set does not match the training contract")
    cursors = meta["dataloader"].get("states")
    if not isinstance(cursors, list) or len(cursors) != len(ranks):
        raise ValueError("a full resume boundary requires every data cursor")
    if meta["precision_policy"].get("compute_dtype") == "float16" and not meta.get("amp_scaler"):
        raise ValueError("FP16 resume requires GradScaler state")
    records = {item["path"]: {"size": item["size"], "sha256": item["sha256"]}
               for item in meta["checkpoint_manifest"]["files"]}
    for path in (f"meta_{step:06d}.json", f"tokenizers/{meta['tokenizer']['sha256']}.json"):
        records[path] = _record(root / path)
    budget = meta.get("optimization_run", {}).get("budget")
    if budget is not None:
        ledger = root / "budget_ledger.json"
        records[ledger.name] = _record(ledger)
        charges = json.loads(ledger.read_text(encoding="utf-8"))
        used, cap = charges["used_gpu_seconds"], charges["total_gpu_seconds"]
        if (not math.isfinite(used) or not math.isfinite(cap) or used < budget["used_gpu_seconds"]
                or cap != budget["total_gpu_seconds"]):
            raise ValueError("missing, stale or inconsistent GPU budget ledger")
    return {"step": step, "checkpoint_id": meta["checkpoint_id"], "training_world": len(ranks),
            "files": records}


def _windows(files):
    number = 0
    for name, info in sorted(files.items()):
        if not _NAME.fullmatch(name) or type(info["size"]) is not int or info["size"] < 1:
            raise ValueError("invalid BASE archive path or length")
        for offset in range(0, info["size"], WINDOW):
            yield f"part-{number:08d}", name, offset, min(WINDOW, info["size"] - offset)
            number += 1


def _check_part(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"unsafe DCP partition {path}")
    entries = {}
    for child in path.iterdir():
        if child.name != ".metadata" and not re.fullmatch(r"__[0-9]+_[0-9]+\.distcp", child.name):
            raise ValueError(f"unexpected DCP object {child.name}")
        if child.is_symlink() or not child.is_file():
            raise ValueError(f"unsafe DCP file {child}")
        entries[child.name] = _record(child)
    if ".metadata" not in entries or len(entries) < 2:
        raise ValueError(f"incomplete DCP partition {path}")
    return entries


def _read_archive(root, expected):
    manifest = root / "inventory.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("no complete archive inventory")
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("archive inventory SHA-256 mismatch")
    doc = json.loads(raw)
    if doc["format"] != FORMAT or doc["torch"] != str(torch.__version__):
        raise ValueError("unsupported archive format or PyTorch version")
    native, parts = doc["native"], doc["parts"]
    expected_parts = {part for part, *_ in _windows(native["files"])}
    if not expected_parts or set(parts) != expected_parts:
        raise ValueError("archive partition index mismatch")
    if {p.name for p in root.iterdir()} != expected_parts | {"inventory.json"}:
        raise ValueError("unexpected files or missing DCP partition")
    # DCP metadata may contain pickled objects. Authenticate all file bytes
    # against the independently supplied digest before invoking its loader.
    for part, expected_files in parts.items():
        if _check_part(root / part) != expected_files:
            raise ValueError(f"archive partition SHA-256 mismatch: {part}")
    return native


def _allocate(destination, files, restore):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"choose a new output directory: {destination}")
    total = sum(item["size"] for item in files.values())
    margin = max(512 << 20, total // 20)
    if shutil.disk_usage(destination.parent).free < total + margin:
        raise OSError(f"insufficient output space for {total} bytes plus {margin} bytes of headroom")
    stage = Path(tempfile.mkdtemp(dir=destination.parent, prefix=f".{destination.name}-partial-"))
    print(f"DCP staging directory: {stage}", flush=True)
    if restore:
        (stage / "tokenizers").mkdir()
        for name, info in files.items():
            if not _NAME.fullmatch(name):
                raise ValueError("unsupported output path")
            with (stage / name).open("xb") as stream:
                stream.truncate(info["size"])
    return str(stage)


def _publish(stage, destination):
    # Linux atomic publication without replacing an existing empty directory.
    _sync_directory(stage)
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(stage), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), destination)
    _sync_directory(destination.parent)


def _io(path, tensor, start, write):
    if not tensor.numel():
        return
    fd = os.open(path, (os.O_WRONLY if write else os.O_RDONLY) | os.O_NOFOLLOW)
    try:
        remaining = memoryview(tensor.numpy())
        while remaining:
            moved = os.pwrite(fd, remaining, start) if write else os.preadv(fd, [remaining], start)
            if moved <= 0:
                raise OSError(f"short {'write' if write else 'read'} at {path}:{start}")
            start += moved
            remaining = remaining[moved:]
        if write:
            os.fsync(fd)
    finally:
        os.close(fd)


def _transfer(mesh, path, part, offset, length, restore):
    # DTensor Shard(0) uses torch.chunk's ceil split. Tiny tails are padded
    # deterministically so that even the last IO rank owns a nonempty shard.
    span = max(length, 65536)
    workers = dist.get_world_size()
    width = (span + workers - 1) // workers
    start = dist.get_rank() * width
    size = min(width, span - start)
    count = min(size, max(0, length - start))
    buffer = torch.zeros(size, dtype=torch.uint8, device="cpu")
    if not restore:
        _local(lambda: _io(path, buffer[:count], offset + start, False))
    payload = DTensor.from_local(buffer, device_mesh=mesh, placements=(Shard(0),),
                                 shape=torch.Size([span]), stride=(1,), run_check=False)
    state = {"base_bytes": payload}
    if restore:
        dcp.load(state, checkpoint_id=part)
        _local(lambda: _io(path, state["base_bytes"].to_local()[:count], offset + start, True))
    else:
        dcp.save(state, checkpoint_id=part)
        # Re-read a fresh buffer before publishing the archive. Check actual
        # payloads as well as the manifest of compressed/serialized objects.
        expected = hashlib.sha256(memoryview(buffer.numpy())).digest()
        state = {"base_bytes": DTensor.from_local(
            torch.bitwise_not(buffer), device_mesh=mesh, placements=(Shard(0),),
            shape=torch.Size([span]), stride=(1,), run_check=False)}
        dcp.load(state, checkpoint_id=part)

        def check_readback():
            actual = state["base_bytes"].to_local()
            if hashlib.sha256(memoryview(actual.numpy())).digest() != expected:
                raise ValueError(f"DCP readback mismatch for {path.name} at offset {offset + start}")

        _local(check_readback)


def transfer(source, destination, *, step=None, inventory_sha256=None):
    """Pack or restore one immutable BASE checkpoint, collectively on CPU."""
    restore = inventory_sha256 is not None
    if restore == (step is not None) or (not restore and (type(step) is not int or step < 0)):
        raise ValueError("provide exactly one of a nonnegative step or an archive inventory SHA-256")
    if dist.get_backend() != "gloo" or not 1 <= dist.get_world_size() <= 128:
        raise ValueError("archive transport requires a Gloo IO group with 1..128 workers")
    source = Path(source).resolve(strict=True)
    target = Path(destination)
    destination = target.parent.resolve(strict=True) / target.name
    if destination == source or source in destination.parents:
        raise ValueError("the output directory must be outside the input tree")
    args = (str(source), str(destination), step, inventory_sha256, str(torch.__version__))
    contracts = [None] * dist.get_world_size()
    dist.all_gather_object(contracts, args)
    if any(contract != args for contract in contracts):
        raise ValueError("archive workers disagree about settings")
    def inventory():
        return _read_archive(source, inventory_sha256) if restore else _inventory(source, step)

    native = _root(inventory)
    if dist.get_world_size() != int(os.environ.get("LOCAL_WORLD_SIZE", 0)):
        # Cross-host path equality alone does not prove a shared mount. Refuse
        # inconsistent snapshots before distributed data or pickle reads.
        def check_mount():
            if dist.get_rank() and inventory() != native:
                raise ValueError("archive inputs differ across hosts")
        _local(check_mount)
    stage = Path(_root(lambda: _allocate(destination, native["files"], restore)))
    from nanochat.distributed.runtime import _probe_directory
    _probe_directory(stage)
    mesh = DeviceMesh.from_group(dist.group.WORLD, "cpu", mesh_dim_names=("io",))
    parts = {}
    for part, name, offset, length in _windows(native["files"]):
        path = (stage if restore else source) / name
        checkpoint = (source if restore else stage) / part
        _transfer(mesh, path, checkpoint, offset, length, restore)
        if not restore:
            parts[part] = _root(lambda: _check_part(checkpoint))
            _root(lambda: _sync_directory(checkpoint))

    def finish():
        if restore:
            if _inventory(stage, native["step"]) != native:
                raise ValueError("restored checkpoint differs from the native inventory")
            _sync_directory(stage / "tokenizers")
            digest = inventory_sha256
        else:
            if _inventory(source, step) != native:
                raise ValueError("source checkpoint changed during archival")
            doc = {"format": FORMAT, "torch": str(torch.__version__), "native": native, "parts": parts}
            raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
            digest = hashlib.sha256(raw).hexdigest()
            with (stage / "inventory.json").open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        _publish(stage, destination)
        return {"operation": "restore" if restore else "pack", "output": str(destination),
                "step": native["step"], "checkpoint_id": native["checkpoint_id"],
                "training_world": native["training_world"], "io_world": dist.get_world_size(),
                "inventory_sha256": digest}

    return _root(finish)
