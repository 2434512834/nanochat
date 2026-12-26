"""Read-only BASE inventory checks. Never deserialize tensor or DCP payloads."""

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

from nanochat.base_rng import _unpack
from nanochat.model_config import parse_model_config

from .topology import parse_document

WINDOW = 128 << 20
NATIVE_NAME = re.compile(
    r"(?:model_[0-9]+\.pt|optim_[0-9]+_rank[0-9]+\.pt|meta_[0-9]+\.json"
    r"|tokenizers/[0-9a-f]{64}\.json|budget_ledger\.json)"
)


def validate_inventory(native):
    """Reject incomplete identity/rank sets before staging or reading DCP metadata."""
    if not isinstance(native, dict) or set(native) != {"step", "checkpoint_id", "training_world", "files"}:
        raise ValueError("invalid BASE inventory fields")
    step, world, files = native["step"], native["training_world"], native["files"]
    if (
        type(step) is not int
        or step < 0
        or type(world) is not int
        or world < 1
        or not isinstance(native["checkpoint_id"], str)
        or not re.fullmatch("[0-9a-f]{32}", native["checkpoint_id"])
        or not isinstance(files, dict)
        or len(files) not in (world + 3, world + 4)
    ):
        raise ValueError("invalid BASE checkpoint identity or rank count")
    required = {f"model_{step:06d}.pt", f"meta_{step:06d}.json"}
    required.update(f"optim_{step:06d}_rank{rank}.pt" for rank in range(world))
    other = set(files) - required - {"budget_ledger.json"}
    if not required <= files.keys() or len(other) != 1:
        raise ValueError("missing or unexpected BASE archive shard")
    tokenizer = other.pop()
    if not re.fullmatch(r"tokenizers/[0-9a-f]{64}\.json", tokenizer):
        raise ValueError("invalid tokenizer path")
    for name, info in files.items():
        if (
            not isinstance(info, dict)
            or set(info) != {"size", "sha256"}
            or type(info["size"]) is not int
            or not 0 < info["size"] < 2**63
            or not isinstance(info["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", info["sha256"])
        ):
            raise ValueError(f"invalid archive file record {name}")
    if tokenizer != f"tokenizers/{files[tokenizer]['sha256']}.json":
        raise ValueError("tokenizer digest does not match archive path")


def windows(files):
    number = 0
    for name, info in sorted(files.items()):
        if not NATIVE_NAME.fullmatch(name) or type(info["size"]) is not int or info["size"] < 1:
            raise ValueError("invalid BASE archive path or length")
        for offset in range(0, info["size"], WINDOW):
            yield f"part-{number:08d}", name, offset, min(WINDOW, info["size"] - offset)
            number += 1


def _matches(value, expected):
    return type(value) is type(expected) and value == expected


def _check_scaler(scaler):
    if (
        not isinstance(scaler, dict)
        or any(
            type(scaler.get(k)) not in (int, float) or not math.isfinite(scaler[k])
            for k in ("scale", "growth_factor", "backoff_factor")
        )
        or scaler["scale"] <= 0
        or scaler["growth_factor"] <= 1
        or not 0 < scaler["backoff_factor"] < 1
        or type(scaler.get("growth_interval")) is not int
        or type(scaler.get("_growth_tracker")) is not int
        or not 0 <= scaler["_growth_tracker"] < scaler["growth_interval"]
    ):
        raise ValueError("missing or invalid FP16 GradScaler")


def check_resume_contract(plan, meta):
    """Compare a BASE v2 training boundary with the proposed fixed layout."""
    contract = plan["checkpoint"]
    training = plan["training"]
    if not contract["native_layout"]:
        raise ValueError("this topology has no native distributed BASE restore contract")
    if (
        not _matches(meta.get("checkpoint_format_version"), 2)
        or meta.get("checkpoint_kind") == "diagnostic"
        or meta.get("model_config_sha256") != contract["model_config_sha256"]
    ):
        raise ValueError("incompatible checkpoint format, kind or model")
    parse_model_config(meta, require_digest=True)
    for key in ("parallel", "optimizer_ranks"):
        if json.dumps(meta.get(key), sort_keys=True) != json.dumps(contract[key], sort_keys=True):
            raise ValueError(f"resume {key} differ from plan")
    schedule = meta["training_schedule"]
    if (
        type(schedule["num_iterations"]) is not int
        or schedule["num_iterations"] < 1
        or type(meta["step"]) is not int
        or not 0 <= meta["step"] <= schedule["num_iterations"]
        or schedule["matrix_optimizer"] != training["matrix_optimizer"]
        or schedule["matrix_optimizer"] != meta["user_config"]["matrix_optimizer"]
        or schedule.get("strict_replay", False) is not training["strict_replay"]
        or schedule["lr_update_endpoint"] is not True
        or not _matches(schedule["total_batch_size"], training["total_batch_size"])
        or not _matches(schedule["grad_accum_steps"], plan["batch"]["accumulation_steps"])
        or not _matches(meta["device_batch_size"], training["device_batch_size"])
        or meta["precision_policy"]["compute_dtype"] != plan["model"]["model_config"]["compute_dtype"]
        or meta["training_policy"]["target_weighting"] != "global_valid_token"
    ):
        raise ValueError("incompatible BASE schedule, precision or target weighting")
    scaler = meta.get("amp_scaler")
    if contract["scaler_required"]:
        _check_scaler(scaler)
    elif scaler is not None:
        raise ValueError("unexpected GradScaler")
    if (
        meta["user_config"].get("continual_config")
        or meta["user_config"].get("exposure_audit_dir")
        or meta["training_policy"].get("exposure_audit")
    ):
        raise ValueError("requires an external coordinated snapshot")
    states, loop = meta["dataloader"]["states"], meta["loop_state"]
    world = plan["world_size"]
    if (
        not _matches(loop["rng_version"], 2)
        or not isinstance(states, list)
        or len(states) != world
        or not isinstance(loop["torch_rng_states"], list)
        or len(loop["torch_rng_states"]) != world
    ):
        raise ValueError("missing rank RNG or data cursor")
    for rank, state in enumerate(states):
        _unpack(loop["torch_rng_states"][rank], rank)
        config = state["config"]
        if (
            not _matches(state["version"], 2)
            or not _matches(config["rank"], rank)
            or not _matches(config["world_size"], world)
            or config["split"] != "train"
            or not _matches(config["batch_size"], training["device_batch_size"])
            or not _matches(config["sequence_length"], plan["model"]["model_config"]["sequence_len"])
            or not re.fullmatch("[0-9a-f]{64}", config["dataset_signature"])
            or dict(config, rank=0) != states[0]["config"]
            or type(config["shuffle_seed"]) is not int
            or config["shuffle_seed"] != schedule["data_shuffle_seed"]
            or not isinstance(state["buffer"], list)
            or not isinstance(state["buffer_offsets"], list)
            or len(state["buffer"]) != len(state["buffer_offsets"])
            or type(state["cursor"]["epoch"]) is not int
            or state["cursor"]["epoch"] < 1
            or type(state["cursor"]["row_pos"]) is not int
            or state["cursor"]["row_pos"] < 0
            or type(state["cursor"]["group_pos"]) is not int
            or state["cursor"]["group_pos"] < 0
            or state["cursor"]["group_pos"] % world != rank
        ):
            raise ValueError(f"rank {rank} cursor or dataset binding differs")


def _measure(path):
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"invalid file type {path}")
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    after = path.lstat()
    if (
        not os.path.samestat(before, after)
        or before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ctime_ns != after.st_ctime_ns
    ):
        raise ValueError(f"file changed during inventory: {path}")
    return {"size": before.st_size, "sha256": digest.hexdigest()}


def budget_record(ledger, budget):
    if ledger.is_symlink() or not ledger.is_file():
        raise ValueError("missing budget ledger")
    raw = ledger.read_bytes()
    charges = parse_document(raw)
    used, cap = charges["used_gpu_seconds"], charges["total_gpu_seconds"]
    if (
        any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in (used, cap, budget["used_gpu_seconds"], budget["total_gpu_seconds"])
        )
        or not 0 <= budget["used_gpu_seconds"] <= used
        or cap <= 0
        or cap != budget["total_gpu_seconds"]
    ):
        raise ValueError("missing, stale or inconsistent GPU budget ledger")
    return {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def inspect_resume(plan, path, digest):
    """Bind a trusted metadata digest and verify byte integrity, without torch.load."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or (path.parent / "tokenizers").is_symlink():
        raise ValueError("expected regular BASE metadata and local tokenizers")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("metadata SHA-256 mismatch")
    meta = parse_document(raw)
    try:
        check_resume_contract(plan, meta)
        step = meta["step"]
        if path.name != f"meta_{step:06d}.json":
            raise ValueError("metadata step mismatch")
        manifest = meta["checkpoint_manifest"]
        if (
            set(manifest) != {"version", "files"}
            or not _matches(manifest["version"], 2)
            or not isinstance(manifest["files"], list)
        ):
            raise ValueError("invalid checkpoint manifest")
        files = {path.name: {"size": len(raw), "sha256": digest}}
        for record in manifest["files"]:
            name = record["path"]
            if (
                set(record) != {"path", "size", "sha256"}
                or name in files
                or not re.fullmatch(r"(model_\d+|optim_\d+_rank\d+)\.pt", name)
            ):
                raise ValueError("duplicate or invalid checkpoint shard")
            files[name] = {"size": record["size"], "sha256": record["sha256"]}
        tokenizer = meta["tokenizer"]["sha256"]
        if not re.fullmatch("[0-9a-f]{64}", tokenizer) or meta.get("tokenizer_hash", tokenizer) != tokenizer:
            raise ValueError("invalid tokenizer digest")
        token_path = f"tokenizers/{tokenizer}.json"
        files[token_path] = _measure(path.parent / token_path)
        budget = meta.get("optimization_run", {}).get("budget")
        if budget is not None:
            ledger = path.parent / "budget_ledger.json"
            files[ledger.name] = budget_record(ledger, budget)
        native = {
            "step": step,
            "checkpoint_id": meta["checkpoint_id"],
            "training_world": plan["world_size"],
            "files": files,
        }
        validate_inventory(native)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f"invalid BASE metadata: {exc}") from exc
    for name, expected in files.items():
        if name != token_path and _measure(path.parent / name) != expected:
            raise ValueError(f"size or SHA-256 mismatch: {name}")
    return {
        "inventory": native,
        "dcp_windows": sum((x["size"] + WINDOW - 1) // WINDOW for x in files.values()),
        "tensor_state_verified": False,
        "exact_replay_verified": False,
    }
