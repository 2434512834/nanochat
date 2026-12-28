"""Read-only checks for an exact-resume candidate, before constructing a model."""

import math
import random

import torch

from scripts.chat_sft_core import validate_training_rng_snapshot


def _count(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {name}")
    return value


def _number(value, name):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"invalid {name}")
    return value


def _scaler(state, fp16):
    if not fp16:
        if state is not None:
            raise ValueError("unexpected GradScaler state for non-FP16 training")
        return
    if (not isinstance(state, dict) or _number(state.get("scale"), "GradScaler scale") <= 0
            or _number(state.get("growth_factor"), "GradScaler growth") <= 1
            or not 0 < _number(state.get("backoff_factor"), "GradScaler backoff") < 1
            or _count(state.get("_growth_tracker"), "GradScaler tracker")
            >= _count(state.get("growth_interval"), "GradScaler interval", 1)):
        raise ValueError("missing or invalid FP16 GradScaler state")


def validate_base_lr_schedule(config, schedule):
    """Both copies must describe the same trajectory before restoring options."""
    for key in ("warmup_steps", "warmdown_ratio", "final_lr_frac"):
        for source in (config, schedule):
            value = source.get(key)
            if key == "warmup_steps":
                _count(value, key)
            elif _number(value, key) < 0 or (key == "warmdown_ratio" and value > 1):
                raise ValueError(f"invalid {key}")
        if config[key] != schedule[key]:
            raise ValueError(f"inconsistent BASE training schedule: {key}")


def _base(meta, step, world, fp16):
    from nanochat.dataloader import validate_buffer_references, validate_read_epoch_progress

    schedule = meta["training_schedule"]
    config = meta["user_config"]
    if (not isinstance(config, dict) or not isinstance(schedule, dict)
            or _count(schedule["num_iterations"], "iteration budget", 1) < step
            or schedule["lr_update_endpoint"] is not True
            or schedule.get("lr_policy") != "nanochat-linear-v1"
            or schedule.get("matrix_optimizer", "muon") != "muon"
            or config.get("matrix_optimizer", "muon") != "muon"
            or not meta.get("optimizer_lr_policy") or not meta.get("validation_data_fingerprint")):
        raise ValueError("missing or inconsistent BASE training schedule")
    _count(schedule["total_batch_size"], "batch size", 1)
    _count(schedule["grad_accum_steps"], "gradient accumulation", 1)
    validate_base_lr_schedule(config, schedule)
    for key in ("weight_decay_scaled", "effective_muon_decay"):
        _number(schedule[key], key)
    loop = meta["loop_state"]
    for key in ("smooth_train_loss", "total_training_time"):
        _number(loop[key], key)
    minimum = loop["min_val_bpb"]
    if ((minimum is None) != (meta["val_bpb"] is None)
            or minimum is not None and _number(minimum, "minimum BPB") > _number(meta["val_bpb"], "BPB")):
        raise ValueError("invalid BASE validation history")
    _scaler(meta.get("amp_scaler"), fp16)
    for rank, row in enumerate(meta["dataloader"]["states"]):
        layout = row["config"]
        cursor = row["cursor"]
        validate_buffer_references(row["buffer"])
        validate_read_epoch_progress(row.get("read_epoch_progress"))
        if (type(row["version"]) is not int or row["version"] != 2
                or _count(layout["rank"], "loader rank") != rank
                or _count(layout["world_size"], "loader world size") != world
                or type(layout["shuffle_seed"]) is not int or layout["shuffle_seed"] != schedule["data_shuffle_seed"]
                or not layout["dataset_signature"] or layout["split"] != "train"
                or _count(cursor["group_pos"], "cursor group") % world != rank
                or not isinstance(row["buffer_offsets"], list)
                or len(row["buffer_offsets"]) != len(row["buffer"])
                or any(type(offset) is not int or offset < 1 for offset in row["buffer_offsets"])
                or type(row["empty_rank"]) is not bool or not isinstance(row["bad_sample_stats"], dict)):
            raise ValueError(f"invalid BASE loader state for rank {rank}")
        _count(cursor["epoch"], "cursor epoch", 1)
        _count(cursor["row_pos"], "cursor row")
        _count(cursor.get("window_offset", 0), "shuffle window offset")
        for key in ("epoch", "pq_idx", "rg_idx"):
            _count(row[key], key)


def _sft(state, world, fp16):
    from scripts.sft_admission import ADMITTED_DATA_POLICY, validate_data_budget_policy
    from nanochat.training_routes.lr_schedule import get_lr_multiplier

    config = state["config"]
    validate_data_budget_policy(config.get("data_budget_policy"), config.get("num_iterations"))
    if (config.get("lr_policy") != "nanochat-linear-v1"
            or type(state.get("lr_total_steps")) is not int
            or state["lr_total_steps"] < max(1, state["step"])
            or config["num_iterations"] > 0 and state["lr_total_steps"] != config["num_iterations"]):
        raise ValueError("Invalid SFT learning-rate budget")
    get_lr_multiplier(state["step"], state["lr_total_steps"], config.get("warmup_steps"),
                      config.get("warmdown_ratio"), config.get("final_lr_frac"))
    if config["data_budget_policy"] == ADMITTED_DATA_POLICY and not state.get("admission_plan"):
        raise ValueError("Missing SFT admission plan for finite-epoch training")
    if (state.get("rng_lineage_verified") is not True
            or not isinstance(state["optimizer_groups"], list) or not state["optimizer_groups"]
            or type(state["epoch_exhausted"]) is not bool):
        raise ValueError("incomplete SFT RNG, optimizer or schedule")
    _scaler(state.get("scaler_state"), fp16)
    for key in ("committed_examples", "committed_targets", "processed_input_tokens", "skipped_empty_windows"):
        _count(state[key], key)
    for key in ("smooth_train_loss", "total_training_time"):
        _number(state[key], key)
    for key in ("min_val_bpb", "last_val_bpb"):
        if state[key] is not None:
            _number(state[key], key)
    binding = dict(chat=state["chat_binding"], data_fingerprint=state["data_fingerprint"], split="train")
    for rank, row in enumerate(state["rank_states"]):
        packer = row["packer"]
        if (not isinstance(packer, dict) or packer["data_binding"] != binding
                or _count(packer["rank"], "packer rank") != rank
                or _count(packer["world_size"], "packer world size") != world
                or not isinstance(packer["buffer"], list)
                or len(packer["buffer"]) > _count(packer["buffer_size"], "buffer size", 1)):
            raise ValueError(f"invalid SFT packer for rank {rank}")
        for key in ("cursor", "epoch", "epoch_position", "epoch_valid_count", "input_tokens",
                    "padding_tokens", "padding_input_tokens", "supervised_targets", "cropped_tokens",
                    "emitted_batches", "emitted", "fetched", "bad_cycle"):
            _count(packer[key], key)
        for key in ("backward_counts", "committed_counts", "task_target_counts", "source_target_counts"):
            if not isinstance(row[key], dict) or any(type(n) is not int or n < 0 for n in row[key].values()):
                raise ValueError(f"invalid SFT {key} for rank {rank}")


def _rl(meta, state, step, world):
    from scripts.chat_rl_state import validate_resume_state
    config = state["config"]
    examples = _count(config["examples_per_step"], "examples per step", 1)
    if (examples % world or config != meta["user_config"] or state["base_seed"] != config["sampling_base_seed"]
            or not isinstance(state["validation_partition"], dict) or not state["policy_probe_sha256"]
            or not meta.get("source_checkpoint_id")):
        raise ValueError("invalid RL rollout configuration or provenance")
    validate_resume_state(
        state, step=step, world_size=world, num_attempts=_count(state["num_attempts"], "attempt budget", 1),
        examples_per_rank=examples // world, data_fingerprint=state["data_fingerprint"],
        eval_data_fingerprint=state["eval_data_fingerprint"], validation_partition=state["validation_partition"],
    )
    if _count(state["no_signal_windows"], "no-signal windows") > step - state["successful_update_step"]:
        raise ValueError("invalid RL no-signal count")
    for row in state["rank_states"]:
        _count(row["local_example_cursor"], "RL example cursor")


def validate_resume_state(meta, step, world):
    """Validate one unambiguous stage, including all ranks, without advancing RNG."""
    keys = meta.keys() & {"dataloader", "sft_resume", "rl_resume", "stage_resume"}
    if len(keys) != 1:
        raise ValueError("expected exactly one training stage")
    key = keys.pop()
    state = meta[key]
    rows = state["states" if key == "dataloader" else "rank_states"]
    if not isinstance(rows, list) or len(rows) != world:
        raise ValueError("resume data state does not cover every optimizer rank")
    precision = meta["precision_policy"]
    device = precision["device"].split(":")[0]
    dtype = precision["compute_dtype"].removeprefix("torch.")
    if device not in ("cpu", "cuda", "mps") or dtype not in ("float16", "float32", "bfloat16"):
        raise ValueError("invalid training precision policy")
    if "monitor_state" in meta or "monitor_state" in meta.get("training_state_locations", {}):
        from nanochat.training_ops.health import validate_monitor_state
        monitor = meta["monitor_state"]
        validate_monitor_state(monitor, step, config=monitor["config"], protocol=monitor["protocol"])
    if key == "dataloader":
        _base(meta, step, world, dtype == "float16")
        return
    if any(_count(row["rank"], "rank") != rank for rank, row in enumerate(rows)):
        raise ValueError("misaligned rank state")
    if key == "stage_resume":
        from nanochat.common import portable_precision

        contract = state["contract"]
        version = contract["version"]
        # Older writers can omit informational precision fields. Preserve
        # exact equality for those records, and require canonical parity
        # whenever the local device representation differs.
        same_precision = (version == 1 and contract["precision"] == precision
                          or portable_precision(contract["precision"]) == portable_precision(precision))
        if (_count(state["completed"], "completed updates") != step or version not in (1, 2)
                or contract.get("world_size", 1) != world
                or not same_precision
                or not contract["training"] or "before" not in meta["stage_training"]
                or any(meta["stage_training"].get(k) != v for k, v in contract["training"].items())):
            raise ValueError("invalid stage resume contract")
        return
    layout = state["config"] if key == "sft_resume" else state
    if (_count(state["step"], "step") != step or not isinstance(state["data_fingerprint"], str)
            or not state["data_fingerprint"] or _count(layout["world_size"], "world size") != world
            or layout["device_type"] != device or layout["compute_dtype"].removeprefix("torch.") != dtype):
        raise ValueError(f"inconsistent {key} configuration")
    for row in rows:
        validate_training_rng_snapshot(row["rng"], requires_cuda=device == "cuda")
    if key == "sft_resume":
        if not meta.get("sft_parent_id"):
            raise ValueError("missing SFT parent checkpoint")
        _sft(state, world, dtype == "float16")
    else:
        _rl(meta, state, step, world)


def validate_optimizer_shard(meta, shard):
    """Inspect memory-mapped state without moving optimizer tensors to the GPU."""
    groups = shard.get("param_groups")
    state = shard.get("state")
    if not isinstance(state, dict) or not isinstance(groups, list) or not groups:
        raise ValueError("missing optimizer state or parameter groups")
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("params"), list):
            raise ValueError("invalid optimizer parameter group")
        _number(group["lr"], "optimizer learning rate")
        if "stage_resume" not in meta:
            _number(group["initial_lr"], "initial learning rate")
    updates = meta.get("rl_resume", {}).get("successful_update_step", meta["step"])
    if updates and not state and any(group["params"] for group in groups):
        raise ValueError("empty optimizer state after successful updates")
    if "stage_resume" not in meta:
        from nanochat.optimizer_state import validate_slot_layout
        validate_slot_layout(groups, state, require_initialized=bool(updates))
    else:
        from nanochat.optimizer_state import validate_slot_layout
        validate_slot_layout(groups, state, require_initialized=bool(updates))
        rng = shard["stage_rng"]
        random.Random(0).setstate(rng["sampler"])
        torch.Generator(device="cpu").set_state(rng["cpu"])
        cuda = rng["cuda"]
        if meta["precision_policy"]["device"].startswith("cuda"):
            if not isinstance(cuda, torch.Tensor) or cuda.dtype != torch.uint8 or cuda.ndim != 1 or not cuda.numel():
                raise ValueError("invalid stage CUDA RNG")
        elif cuda is not None:
            raise ValueError("stage CUDA RNG disagrees with the saved device")
