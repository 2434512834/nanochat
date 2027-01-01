"""Bounded, testable conversation packing for supervised fine tuning.

The logical identity of an example is its index in the task mixture. Repeated
mixture entries are therefore distinct training examples even when their text is
identical. In epoch mode each index belongs to exactly one rank and is fetched
once; the packing buffer never reads into the next epoch.
"""

from contextlib import nullcontext
from collections import Counter
from copy import copy
from dataclasses import dataclass
from itertools import islice
import math
import random

import numpy as np
import torch

from nanochat.chat_protocol import (
    SFT_RESUME_VERSION, UnsupportedChatFieldError, render_complete_supervised_prefix, validate_chat_fields,
)
from nanochat.reasoning.protocol import REGION_IDS, REGION_SCHEMA_VERSION
from nanochat.run_identity import record_run_event
from nanochat.supervised_loss import supervised_example_error


DEFAULT_MAX_SFT_CHARS = 100_000


def resolve_sft_packing_policy(requested, saved=None):
    """Use best_fit for new runs and retain the saved spelling in old runs."""
    requested = "best_fit" if requested == "bfd" else requested
    if saved is not None:
        if requested is not None and requested != ("best_fit" if saved == "bfd" else saved):
            raise ValueError("--sft-packing-policy conflicts with the SFT checkpoint")
        return saved
    return requested or "best_fit"


def set_bf16_sft_adamw_epsilon(optimizer):
    """Reduce AdamW's gain on near-zero gradients when starting BF16 SFT."""
    for group in optimizer.param_groups:
        if group["kind"] == "adamw":
            # Keep tiny quantization perturbations from immediately becoming a
            # nearly full sign update after the first moment bias correction.
            group["eps"] = 1e-8


def capture_training_rng(device):
    """Capture the process RNGs at a committed SFT update boundary as JSON data."""
    device_type = torch.device(device).type
    numpy_kind, numpy_keys, numpy_pos, numpy_has_gauss, numpy_cached_gaussian = np.random.get_state()
    return {
        "torch_cpu": torch.get_rng_state().tolist(),
        "torch_cuda": torch.cuda.get_rng_state(device).tolist() if device_type == "cuda" else None,
        "python": random.getstate(),
        "numpy": {
            "kind": numpy_kind,
            "keys": numpy_keys.tolist(),
            "pos": numpy_pos,
            "has_gauss": numpy_has_gauss,
            "cached_gaussian": numpy_cached_gaussian,
        },
    }


def _rng_byte_tensor(value, name):
    if (not isinstance(value, list) or not value or
            any(type(byte) is not int or not 0 <= byte <= 255 for byte in value)):
        raise ValueError(f"SFT RNG {name} must be a nonempty byte list")
    return torch.tensor(value, dtype=torch.uint8)


def _decode_training_rng(state, device):
    """Validate a JSON-decoded snapshot without changing process RNGs."""
    if not isinstance(state, dict):
        raise ValueError("SFT RNG snapshot must be an object")
    device_type = torch.device(device).type
    cpu = _rng_byte_tensor(state.get("torch_cpu"), "torch_cpu")
    cuda_value = state.get("torch_cuda")
    if device_type == "cuda":
        cuda = _rng_byte_tensor(cuda_value, "torch_cuda")
    elif cuda_value is not None:
        raise ValueError("SFT RNG CUDA state disagrees with the current device")
    else:
        cuda = None

    python_value = state.get("python")
    if (not isinstance(python_value, (list, tuple)) or len(python_value) != 3 or
            not isinstance(python_value[1], (list, tuple))):
        raise ValueError("SFT RNG Python state is malformed")
    python_state = (python_value[0], tuple(python_value[1]), python_value[2])
    numpy_value = state.get("numpy")
    if not isinstance(numpy_value, dict):
        raise ValueError("SFT RNG NumPy state is malformed")
    keys = numpy_value.get("keys")
    if (not isinstance(keys, list) or len(keys) != 624 or
            any(type(key) is not int or not 0 <= key < 2**32 for key in keys)):
        raise ValueError("SFT RNG NumPy keys must contain 624 uint32 values")
    numpy_state = (
        numpy_value.get("kind"), np.asarray(keys, dtype=np.uint32),
        numpy_value.get("pos"), numpy_value.get("has_gauss"),
        numpy_value.get("cached_gaussian"),
    )
    try:
        torch.Generator(device="cpu").set_state(cpu)
        if cuda is not None:
            torch.Generator(device=device).set_state(cuda)
        random.Random().setstate(python_state)
        np.random.RandomState().set_state(numpy_state)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"SFT RNG snapshot is invalid: {error}") from error
    return cpu, cuda, python_state, numpy_state


def validate_training_rng_snapshot(state, *, requires_cuda=False):
    """Check a saved SFT RNG snapshot on CPU, including CUDA bytes if present."""
    _decode_training_rng({**state, "torch_cuda": None}, "cpu")
    if requires_cuda:
        _rng_byte_tensor(state.get("torch_cuda"), "torch_cuda")
    elif state.get("torch_cuda") is not None:
        raise ValueError("SFT RNG CUDA state disagrees with the saved device")


def restore_training_rng(state, device):
    """Restore the saved state immediately before the next real SFT window."""
    cpu, cuda, python_state, numpy_state = _decode_training_rng(state, device)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)
    random.setstate(python_state)
    np.random.set_state(numpy_state)


def record_sft_event(recorder, event, *, step, master_process, ddp, **fields):
    record_run_event(recorder, event, f"Cannot write SFT {event} run event",
                     step=step, master_process=master_process, ddp=ddp, **fields)


class OversizedConversationError(ValueError):
    """A source record exceeds the configured pre-tokenization character cap."""


def resolve_sft_value(explicit_value, fallback, source, saved_resume_config=None, key=None):
    """Resolve a CLI value, including effective values saved in an SFT checkpoint."""
    if explicit_value is not None:
        return explicit_value
    if saved_resume_config is not None:
        if key not in saved_resume_config:
            raise ValueError(f"SFT resume configuration is missing {key}")
        return saved_resume_config[key]
    return source if source is not None else fallback


def inherited_base_lr_scale(metadata):
    """Use the recorded scale, or unit scale for a model-only source."""
    if ("training_schedule" in metadata or "optimizer_group_initial_lrs" in metadata) and "base_lr_scale" not in metadata:
        raise ValueError("Base checkpoint is missing base_lr_scale")
    scale = metadata.get("base_lr_scale", 1.0)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Base checkpoint LR scale must be positive and finite")
    return scale


def base_optimizer_layout(source, groups, *, expert_parallel):
    """Return SFT-aligned BASE peaks and whether expert ownership changed."""
    rates = source.get("optimizer_group_initial_lrs")
    base_ep = source.get("user_config", {}).get("expert_parallel")
    if base_ep is not None and type(base_ep) is not bool:
        raise ValueError("Base checkpoint has invalid expert_parallel setting")
    if rates is None:
        return None, base_ep is not None and base_ep != expert_parallel
    if (not isinstance(rates, list)
            or any(type(lr) not in (int, float) or not math.isfinite(lr) or lr < 0 for lr in rates)):
        raise ValueError("Base checkpoint has invalid optimizer-group peak learning rates")

    if base_ep is None:
        raise ValueError("Base checkpoint with optimizer-group peak learning rates must declare expert_parallel")
    if expert_parallel and not base_ep:
        # GPT.setup_optimizer splits a single Muon (shape, block_rows) bucket
        # into shared and rank-local groups. AdamW roles always stay distinct.
        buckets = {}
        slots = []
        for index, group in enumerate(groups):
            key = ((group["params"][0].shape, group.get("block_rows", 0))
                   if group["kind"] == "muon" else index)
            slots.append(buckets.setdefault(key, len(buckets)))
        if len(rates) != len(buckets):
            raise ValueError("Base checkpoint peaks do not match the unpartitioned optimizer groups")
        rates = [rates[slot] for slot in slots]
    if len(rates) != len(groups):
        raise ValueError("Base checkpoint peaks do not match the optimizer groups")
    return rates, base_ep != expert_parallel


def validation_capacity(batch_rows, context, dataset_examples):
    """Upper bounds from the smallest complete, supervised conversation."""
    # BOS, user start/text/end, assistant start/text/end occupy seven slots.
    examples = min(dataset_examples, batch_rows * ((context + 1) // 7))
    targets = batch_rows * max(0, context - 4)
    return examples, targets


def _validation_rejection(metrics, min_examples, min_targets, min_task_examples, expected_tasks):
    if metrics.get("coverage_verified") is not True:
        return "coverage_unverified"
    if type(metrics.get("evaluated_examples")) is not int or metrics["evaluated_examples"] < min_examples:
        return "too_few_examples"
    if type(metrics.get("valid_targets")) is not int or metrics["valid_targets"] < min_targets:
        return "too_few_targets"
    task_counts = metrics.get("task_counts") or {}
    if (not isinstance(task_counts, dict) or any(
        type(task_counts.get(task)) is not int or task_counts[task] < min_task_examples
        for task in expected_tasks
    )):
        return "missing_task_coverage"
    return None


def validate_sft_final_eval_report(report, step, checkpoint_id, *, metadata, require_qualified=False):
    if (not isinstance(report, dict) or type(report.get("step")) is not int or report["step"] != step
            or not isinstance(checkpoint_id, str) or not checkpoint_id
            or report.get("checkpoint_id") != checkpoint_id):
        raise ValueError("SFT final evaluation report belongs to a different checkpoint")
    protocol = metadata.get("sft_eval_protocol")
    if not isinstance(protocol, dict) or protocol.get("version") != 3:
        raise ValueError("Unsupported SFT final evaluation protocol; expected version 3")
    resume = metadata.get("sft_resume") or {}
    expected = resume.get("data_fingerprint")
    if (not isinstance(expected, str) or not expected
            or report.get("evaluation_data_fingerprint") != expected):
        raise ValueError("SFT final evaluation belongs to different validation data")
    status = report.get("status")
    if status not in (
        "complete", "early_stopped", "evaluation_unqualified", "evaluation_failed",
    ):
        raise ValueError("SFT final evaluation has no valid completion status")
    if status == "evaluation_failed":
        if require_qualified:
            raise ValueError("SFT final evaluation failed")
        if not isinstance(report.get("error"), str) or not report["error"]:
            raise ValueError("SFT final evaluation failure has no error details")
        return
    if (not isinstance(report.get("chatcore"), dict)
            or any(name not in report or (report[name] is not None and not isinstance(report[name], dict))
                   for name in ("validation", "test"))):
        raise ValueError("SFT final evaluation report is incomplete")
    def valid_metrics(metrics):
        return (isinstance(metrics, dict) and type(metrics.get("bpb")) in (int, float)
                and 0 <= metrics["bpb"] < math.inf
                and all(type(metrics.get(key)) is int and metrics[key] > 0
                        for key in ("valid_targets", "valid_bytes")))

    val = report["validation"]
    qualification = val.get("qualification") if isinstance(val, dict) else None
    if not valid_metrics(val) or not isinstance(qualification, dict) or type(qualification.get("accepted")) is not bool:
        raise ValueError("SFT final validation needs finite BPB, positive counts and qualification evidence")
    qualified = qualification["accepted"]
    if qualified != (status in ("complete", "early_stopped")):
        raise ValueError("SFT final evaluation status differs from its qualification")
    config = resume.get("config", {})
    thresholds = [config.get(name) for name in ("min_val_examples", "min_val_targets", "min_val_task_examples")]
    expected_tasks = protocol.get("validation_tasks")
    if (any(type(value) is not int or value < 1 for value in thresholds)
            or not isinstance(expected_tasks, list) or not expected_tasks
            or any(not isinstance(task, str) or not task for task in expected_tasks)
            or sorted(set(expected_tasks)) != expected_tasks):
        raise ValueError("SFT final evaluation has no valid checkpoint qualification policy")
    rejection = _validation_rejection(val, *thresholds, expected_tasks)
    if qualified != (rejection is None):
        raise ValueError("SFT final validation qualification conflicts with scored coverage")
    if qualified and (set(val["task_counts"]) - set(expected_tasks)
                      or sum(val["task_counts"].values()) != val["evaluated_examples"]):
        raise ValueError("SFT final validation task counts disagree with distinct examples")
    if require_qualified and not qualified:
        raise ValueError("SFT final validation did not qualify")
    if status == "evaluation_unqualified":
        return
    if status == "early_stopped":
        early_stop = resume.get("early_stop_state") or {}
        if early_stop.get("stopped") is not True or early_stop.get("last_evaluation_step") != step:
            raise ValueError("SFT final evaluation lacks evidence of qualified early stopping")
    elif type(resume.get("lr_total_steps")) is not int or resume["lr_total_steps"] != step:
        raise ValueError("SFT final evaluation does not match the planned update budget")
    if protocol.get("test_steps", 0) and not valid_metrics(report["test"]):
        raise ValueError("SFT final evaluation is missing required test metrics")
    if protocol.get("chatcore_required"):
        chatcore = report["chatcore"]
        tasks = chatcore.get("tasks")
        if (not isinstance(tasks, dict) or not tasks
                or any(type(chatcore.get(key)) not in (int, float) or not math.isfinite(chatcore[key])
                       for key in ("overall", "categorical"))
                or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in tasks.values())):
            raise ValueError("SFT final evaluation is missing required ChatCORE metrics")


def peak_learning_rates(param_groups):
    """Read the fixed peak rates once, after optimizer restoration."""
    rates = tuple(group["initial_lr"] for group in param_groups)
    if any(not math.isfinite(rate) or rate < 0 for rate in rates):
        raise ValueError("SFT peak learning rates must be finite and nonnegative")
    if not any(rates):
        raise ValueError("SFT needs a positive FP32 peak learning rate")
    from nanochat.training_routes.decay import check_stage_lr
    check_stage_lr(max(rates), min(rate for rate in rates if rate))
    return rates


def effective_token_scale(world_size, global_targets):
    """Scale local summed loss before an AVG gradient all-reduce."""
    if world_size < 1 or global_targets < 1:
        raise ValueError("Global effective target count must be positive")
    return world_size / global_targets


def split_task_holdout(task, *, max_holdout, fraction=0.05):
    """Share one shuffled task table between disjoint train and dev views."""
    if (task.start != 0 or task.stop is not None or task.step != 1
            or type(max_holdout) is not int or max_holdout < 1
            or not math.isfinite(fraction) or not 0 < fraction < 1):
        raise ValueError("holdout requires a full task and a valid split policy")
    size = len(task)
    if size < 2:
        raise ValueError("holdout requires at least two examples")
    dev_size = min(max_holdout, max(1, math.ceil(size * fraction)), size - 1)
    boundary = size - dev_size
    train, dev = copy(task), copy(task)
    train.stop = boundary
    dev.start = boundary
    return train, dev, boundary


def update_objective_ema(state, loss, beta):
    """Count only observed objectives."""
    count = state.get("updates", 0) + 1
    value = beta * state.get("value", 0.0) + (1 - beta) * loss
    return {"updates": count, "value": value}, value / (1 - beta ** count)


def initial_early_stop_state():
    return {
        "best_bpb": None,
        "best_step": None,
        "bad_evaluations": 0,
        "ineligible_streak": 0,
        "last_evaluation_step": None,
        "stopped": False,
    }


def advance_early_stopping(state, step, metrics, *, patience, min_delta,
                           min_examples, min_targets, min_task_examples, expected_tasks, final=False):
    """Count only complete, independent validation evidence toward SFT stopping."""
    if step < 0 or patience < 0 or min_delta < 0:
        raise ValueError("invalid SFT early-stopping step or policy")
    if min_examples < 1 or min_targets < 1 or min_task_examples < 1:
        raise ValueError("SFT validation thresholds must be positive")
    updated = initial_early_stop_state() | dict(state)
    if updated["last_evaluation_step"] == step:
        return updated, {"accepted": False, "improved": False, "reason": "already_counted"}
    if updated["last_evaluation_step"] is not None and step < updated["last_evaluation_step"]:
        raise ValueError("SFT validation step moved backward")
    updated["last_evaluation_step"] = step
    bpb = metrics.get("bpb")
    if not isinstance(bpb, (int, float)) or not math.isfinite(bpb):
        raise ValueError("SFT validation BPB must be finite")
    reason = _validation_rejection(metrics, min_examples, min_targets, min_task_examples, expected_tasks)
    if reason is not None:
        updated["ineligible_streak"] += 1
        return updated, {"accepted": False, "improved": False, "reason": reason}
    updated["ineligible_streak"] = 0
    best = updated["best_bpb"]
    improved = best is None or bpb < best - min_delta
    # Compare with the best qualified BPB checkpoint, even on a new BPB best.
    reference = updated.get("best_secondary", {})
    current = {}
    regressions = {}
    for key, direction in (("target_ce", 1), ("answer_target_ce", 1),
                           ("assistant_end_accuracy", -1), ("weighted_loss", 1)):
        value = metrics.get(key)
        if value is None or not math.isfinite(value):
            continue
        current[key] = value
        if key in reference and direction * (value - reference[key]) > 0:
            regressions[key] = {"baseline": reference[key], "current": value}
    if improved:
        updated["best_secondary"] = current
        updated["best_bpb"] = bpb
        updated["best_step"] = step
        updated["bad_evaluations"] = 0
    elif not final:
        # A terminal validation may still publish a better checkpoint, but
        # there are no future updates that patience could cancel.
        updated["bad_evaluations"] += 1
        updated["stopped"] = patience > 0 and updated["bad_evaluations"] >= patience
    return updated, {"accepted": True, "improved": improved, "regressions": regressions,
                     "reason": "patience_exhausted" if updated["stopped"] else "accepted"}


def suffix_answer_token_mask(ids, tokenizer, assistant_end_id, text, start_char, end_char):
    """Mark rendered final-part tokens overlapping a declared answer byte span."""
    if not 0 <= start_char < end_char <= len(text):
        raise ValueError("invalid answer character span")
    part_ids = tokenizer.encode(text)
    if (not part_ids or not ids or ids[-1] != assistant_end_id
            or ids[-1 - len(part_ids):-1] != part_ids):
        raise ValueError("answer text does not align with the rendered final assistant part")
    flags = [False] * len(ids)
    byte_start = len(text[:start_char].encode("utf-8"))
    byte_end = len(text[:end_char].encode("utf-8"))
    cursor = 0
    part_start = len(ids) - 1 - len(part_ids)
    for offset, token_id in enumerate(part_ids):
        next_cursor = cursor + len(tokenizer.decode_single_token_bytes(token_id))
        flags[part_start + offset] = cursor < byte_end and next_cursor > byte_start
        cursor = next_cursor
    if not any(flags) or cursor != len(text.encode("utf-8")):
        raise ValueError("answer byte span has no aligned token")
    return flags


def mark_verifiable_answer(rendered, conversation, task, tokenizer, assistant_end_id, *, verifiable=False):
    """Apply the same aligned final-answer regions before train and validation packing."""
    if rendered is None or rendered[3] or not (verifiable or task in ("MMLU", "GSM8K")):
        return rendered
    from nanochat.reasoning.protocol import REGION_IDS

    ids, mask, regions, cropped = rendered
    if REGION_IDS["answer"] in regions:
        return rendered
    answer = conversation["messages"][-1]["content"]
    if task == "GSM8K":
        if not isinstance(answer, list) or not answer or answer[-1].get("type") != "text":
            raise ValueError("GSM8K answer needs a final text part")
        text = answer[-1]["text"]
        delimiter = text.rfind("####")
        if delimiter < 0:
            raise ValueError("GSM8K answer needs a final number delimiter")
        start = delimiter + 4
        while start < len(text) and text[start].isspace():
            start += 1
        end = len(text.rstrip())
    else:
        if not isinstance(answer, str) or not answer:
            raise ValueError("Verifiable answer needs nonempty final text")
        text, start, end = answer, 0, len(answer)
    flags = suffix_answer_token_mask(ids, tokenizer, assistant_end_id, text, start, end)
    if any(flag and not allowed for flag, allowed in zip(flags, mask, strict=True)):
        raise ValueError("Answer span is outside supervised targets")
    return ids, mask, [REGION_IDS["answer"] if flag else region for flag, region in zip(flags, regions)], cropped


def render_sft_example(tokenizer, conversation, capacity, assistant_end, *, task,
                       verifiable=False, reasoning=False, agent_recipe=False, max_chars=DEFAULT_MAX_SFT_CHARS):
    """Render an example with the same token, mask and region contract for training and audit."""
    source_chars = 0
    for message in conversation["messages"]:
        if not isinstance(message, dict):
            validate_chat_fields(conversation)
        content = message.get("content")
        if isinstance(content, str):
            source_chars += len(content)
        elif isinstance(content, list):
            source_chars += sum(len(part["text"]) for part in content
                                if isinstance(part, dict) and isinstance(part.get("text"), str))
        if source_chars > max_chars:
            validate_chat_fields(conversation)
            raise OversizedConversationError("SFT conversation exceeds character cap")

    if agent_recipe and "agent_skip" in conversation:
        from nanochat.training_ops.recipe_sources import render_agent

        ids, mask, regions, _ = render_agent(tokenizer, conversation)
        if len(ids) > capacity or ids[-1] != assistant_end:
            raise ValueError("Incomplete Agent trajectory in frozen recipe")
        return ids, mask, regions, 0

    rendered = render_complete_supervised_prefix(tokenizer, conversation, capacity, assistant_end)
    if rendered and rendered[3]:
        from data.capability_tasks import VERSION as capability_task_version

        if reasoning or conversation.get("generator_version") == capability_task_version:
            return None  # Keep the full problem or memory episode.
    return mark_verifiable_answer(rendered, conversation, task, tokenizer, assistant_end, verifiable=verifiable)


def supervision_labels(source_info):
    """Return stable task and source labels for a committed logical item."""
    if "path" in source_info:
        return source_info.get("task", "LCCC"), source_info["path"]
    if "task" in source_info:
        task = source_info["task"]
        return task, f"{task}:mixture_instance={source_info['task_instance']}"
    return "unlabeled", str(source_info)


def validate_resume_metadata(state, step, data_fingerprint, config, world_size,
                             optimizer_groups, device=None):
    """Reject a resume that would replay a different stream or optimizer policy."""
    if (not isinstance(state, dict) or type(state.get("format_version")) is not int
            or state["format_version"] != SFT_RESUME_VERSION):
        raise ValueError("SFT checkpoint has no supported resumable training state")
    if state.get("step") != step:
        raise ValueError("SFT checkpoint step and loader state disagree")
    if state.get("data_fingerprint") != data_fingerprint:
        raise ValueError("SFT training data changed since the checkpoint")
    saved_config = state.get("config")
    if isinstance(saved_config, dict) and saved_config.get("reset_conversation_positions"):
        raise ValueError("Segmented SFT checkpoints with position resets cannot resume with continuous RoPE")
    if saved_config != config:
        raise ValueError("SFT training configuration or distributed layout differs")
    if state.get("optimizer_groups") != optimizer_groups:
        raise ValueError("SFT optimizer group policy differs from the checkpoint")
    if state.get("scaler_state") is not None:
        raise ValueError("Unsupported GradScaler state")
    rank_states = state.get("rank_states")
    if not isinstance(rank_states, list) or len(rank_states) != world_size:
        raise ValueError("SFT checkpoint has incomplete per-rank loader states")
    if any(not isinstance(item, dict) or not all(
        key in item for key in (
            "packer", "backward_counts", "committed_counts",
            "task_target_counts", "source_target_counts",
        )
    ) for item in rank_states):
        raise ValueError("SFT checkpoint has malformed per-rank loader states")
    if device is None:
        raise ValueError("SFT v3 resume requires the current device for RNG validation")
    if state.get("rng_lineage_verified") is not True:
        raise ValueError("SFT v3 checkpoint requires verified RNG lineage")
    for rank, item in enumerate(rank_states):
        if item.get("rank") != rank:
            raise ValueError(f"SFT v3 checkpoint has an invalid rank state at rank {rank}")
        try:
            _decode_training_rng(item.get("rng"), device)
        except ValueError as error:
            raise ValueError(f"SFT v3 checkpoint has invalid rank {rank} RNG state: {error}") from error
    return rank_states


@dataclass
class PackedBatch:
    rows: list[list[int]]
    masks: list[list[int]]
    item_ids: tuple[int, ...]
    epoch_ids: tuple[int, ...]
    item_target_counts: tuple[int, ...]
    document_ids: list[list[int]]
    region_ids: list[list[int]]

    def trim_eval_padding(self):
        """Remove only the shared padded suffix and trailing empty rows of a finite batch."""
        # In the packer, -1 occurs only after the last document of a row.
        # Neither BOS values nor masked labels distinguish context from padding.
        height = width = 0
        for i, docs in enumerate(self.document_ids):
            if docs[0] == -1:
                continue
            height = i + 1
            width = max(width, len(docs) if docs[-1] != -1 else docs.index(-1))
        if not height or (height == len(self.rows) and width == len(self.rows[0])):
            return self

        def trim(rows):
            if width == len(rows[0]):
                return rows[:height]
            return [row[:width] for row in rows[:height]]

        # Keep the final real token for the right-shifted labels. The caller
        # derives answer spans, task offsets and control levels from this view.
        return PackedBatch(trim(self.rows), trim(self.masks), self.item_ids, self.epoch_ids,
                           self.item_target_counts, trim(self.document_ids), trim(self.region_ids))


def training_batches(packer, device, *, include_document_ids, track_regions, region=nullcontext):
    """Pack speculatively, committing only the state of a consumed batch."""
    from nanochat.stage_prefetch import Supervised, batches

    def prepare():
        producer = copy(packer)
        producer.buffer = list(packer.buffer)
        store = producer.prepared_examples
        if store is not None:
            producer.prepared_examples = store.worker_reader()
        try:
            while True:
                # Counters may grow with corpus size. Send only this batch's changes.
                producer.read_counts = Counter()
                producer.packed_counts = Counter()
                producer.rejected = Counter()
                producer.rejection_records = []
                # Retained examples have immutable contents and unique (epoch, index) keys.
                # Refer to the previous consumer buffer instead of sending all tokens again.
                previous = {entry[:2]: i for i, entry in enumerate(producer.buffer)}
                packed = next(producer, None)
                # Never serialize the dataset, callbacks, SQLite reader or full epoch permutation.
                snapshot = {k: v for k, v in vars(producer).items() if k not in
                            {"dataset", "render", "source_info", "prepared_examples", "_local_order", "data_binding"}}
                snapshot["buffer"] = [previous.get(entry[:2], entry) for entry in producer.buffer]
                if packed is None:
                    yield (snapshot, None), None
                    return
                exposures = tuple(zip(packed.epoch_ids, packed.item_ids, packed.item_target_counts))
                yield (snapshot, exposures), Supervised(
                    packed.rows, packed.masks, packed.document_ids if include_document_ids else None,
                    packed.region_ids if track_regions else None)
        finally:
            if store is not None:
                producer.prepared_examples.close()

    stream = batches(prepare(), device, region=region)
    try:
        for (snapshot, exposures), tensors in stream:
            epoch = packer.epoch
            for key, value in snapshot.items():
                if key in ("read_counts", "packed_counts", "rejected"):
                    getattr(packer, key).update(value)
                elif key == "rejection_records":
                    packer.rejection_records.extend(value)
                elif key == "buffer":
                    packer.buffer = [packer.buffer[v] if isinstance(v, int) else v for v in value]
                else:
                    setattr(packer, key, value)
            if packer.repeat and packer.epoch != epoch:
                packer._local_order = packer._make_local_order()
            if tensors is None:
                return
            inputs, targets, docs, regions = tensors
            yield inputs, targets, exposures, docs, regions
    finally:
        stream.close()


def _best_fit_index(lengths, capacity):
    """Pick the longest fit, keeping input order for ties."""
    best_index = None
    best_length = 0
    for index, length in enumerate(lengths):
        if length == capacity:
            return index
        if best_length < length < capacity:
            best_index, best_length = index, length
    return best_index


class ConversationPacker:
    def __init__(self, dataset, render, bos_token, row_capacity, batch_size,
                 rank=0, world_size=1, buffer_size=100, repeat=False, seed=42,
                 source_info=None, packing_policy="best_fit", data_binding=None, vocab_size=None,
                 prepared_examples=None, indexed_render=False, excluded_examples=frozenset(), assistant_end=None):
        if not len(dataset) or row_capacity < 2 or batch_size < 1 or buffer_size < 1:
            raise ValueError("SFT packing needs a nonempty dataset and positive capacities")
        if not 0 <= rank < world_size:
            raise ValueError("SFT rank must be in [0, world_size)")
        if packing_policy not in ("bfd", "best_fit", "epoch_first"):
            raise ValueError("Unknown SFT packing policy")
        self.dataset = dataset
        self.render = render
        self.indexed_render = indexed_render
        self.source_info = source_info or (lambda index: {"logical_index": index})
        self.bos_token = bos_token
        self.row_capacity = row_capacity
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.buffer_size = buffer_size
        self.repeat = repeat
        self.seed = seed
        self.packing_policy = packing_policy
        self.data_binding = data_binding
        self.vocab_size = vocab_size
        self.assistant_end = assistant_end
        self.prepared_examples = prepared_examples
        self.excluded_examples = excluded_examples
        self.bind_admission_plan = True
        self.epoch = 0
        self.epoch_position = 0
        self._epoch_valid_count = 0
        self._empty_epoch_reported = False
        self._emit_empty = False
        self._local_order = self._make_local_order() if repeat else None
        self.cursor = rank
        self.buffer = []
        self.rejected = Counter()
        self.rejection_records = []
        self.read_counts = Counter()
        self.packed_counts = Counter()
        self.input_tokens = 0
        self.padding_tokens = 0
        self.padding_input_tokens = 0
        self.supervised_targets = 0
        self.cropped_tokens = 0
        self.emitted_batches = 0
        self.emitted = 0
        self.fetched = 0
        self._bad_cycle = 0

    def __iter__(self):
        return self

    def _record_rejection(self, epoch, index, reason):
        self.rejected[reason] += 1
        self.rejection_records.append({
            "epoch": epoch,
            "logical_id": index,
            "reason": reason,
            "source": self.source_info(index),
        })

    def _make_local_order(self):
        order = list(range(len(self.dataset)))
        random.Random(self.seed + self.epoch).shuffle(order)
        return order[self.rank::self.world_size]

    def _fill(self):
        size = len(self.dataset)
        while len(self.buffer) < self.buffer_size:
            if self.repeat:
                if not self._local_order:
                    self._emit_empty = True
                    return
                if self.epoch_position >= len(self._local_order):
                    if self.buffer:
                        return
                    if self._epoch_valid_count == 0 and not self._empty_epoch_reported:
                        self._empty_epoch_reported = True
                        self._emit_empty = True
                        return
                    self.epoch += 1
                    self.epoch_position = 0
                    self._epoch_valid_count = 0
                    self._empty_epoch_reported = False
                    self._local_order = self._make_local_order()
                index = self._local_order[self.epoch_position]
                self.epoch_position += 1
                item_epoch = self.epoch
            else:
                if self.cursor >= size:
                    return
                index = self.cursor
                self.cursor += self.world_size
                item_epoch = 0
            self.fetched += 1
            self.read_counts[index] += 1
            rendered, reason = (self.prepared_examples.get(index) if self.prepared_examples is not None
                                else self.prepare_example(index, item_epoch))
            if rendered is None:
                self._record_rejection(item_epoch, index, reason)
                self._bad_cycle += 1
            else:
                ids, mask, regions, cropped = rendered
                self.buffer.append((item_epoch, index, ids, mask, regions))
                self._epoch_valid_count += 1
                self.cropped_tokens += cropped
                self._bad_cycle = 0

    def prepare_example(self, index, item_epoch=0):
        """The single admission path used by streaming and prepared epochs."""
        if index in self.excluded_examples:
            return None, "heldout_overlap"
        try:
            conversation = self.dataset[index]
        except UnsupportedChatFieldError as error:
            self._fail_unsupported_chat_field(item_epoch, index, error)
        except (AssertionError, IndexError, KeyError, TypeError):
            return None, "invalid_example"
        if conversation is None:
            return None, "empty"
        try:
            rendered = self.render(conversation, index) if self.indexed_render else self.render(conversation)
        except OversizedConversationError:
            return None, "character_limit"
        except UnsupportedChatFieldError as error:
            self._fail_unsupported_chat_field(item_epoch, index, error)
        except (AssertionError, IndexError, KeyError, TypeError, ValueError):
            return None, "invalid_conversation"
        if rendered is None:
            return None, "no_complete_reply"
        if len(rendered) == 4:
            ids, mask, regions, cropped = rendered
        elif len(rendered) in (2, 3):
            ids, mask = rendered[:2]
            cropped = rendered[2] if len(rendered) == 3 else 0
            regions = [REGION_IDS["general"] if flag else REGION_IDS["ignore"] for flag in mask]
        else:
            raise ValueError("SFT renderer returned an invalid token and region record")
        reason = self._supervision_error(ids, mask, regions, cropped)
        if reason == "invalid_regions":
            raise ValueError("SFT rendered region IDs do not match the supervision mask")
        return ((ids, mask, regions, cropped), None) if reason is None else (None, reason)

    def _supervision_error(self, ids, mask, regions, cropped=0):
        return supervised_example_error(
            ids, mask, regions, cropped, capacity=self.row_capacity, vocab_size=self.vocab_size,
            bos_token=self.bos_token if self.vocab_size is not None else None, assistant_end=self.assistant_end)

    def _fail_unsupported_chat_field(self, epoch, index, error):
        self._record_rejection(epoch, index, error.reason_code)
        source = self.rejection_records[-1]["source"]
        raise ValueError(f"SFT logical example {index}, {source}: {error}") from error

    def finite_batch_count(self):
        """Count batches in the verified finite epoch using only conversation lengths."""
        if self.repeat or self.prepared_examples is None:
            raise ValueError("Counting the whole SFT epoch requires a finite admission cache")
        admitted = self.prepared_examples.packing_lengths()
        pending = []
        rows = 0
        while True:
            remaining = self.row_capacity
            while remaining:
                pending.extend(islice(admitted, self.buffer_size - len(pending)))
                best = _best_fit_index(pending, remaining)
                if best is None:
                    break
                remaining -= pending.pop(best)
            if remaining == self.row_capacity:
                return (rows + self.batch_size - 1) // self.batch_size
            rows += 1

    def __next__(self):
        rows, masks, doc_rows, region_rows = [], [], [], []
        item_ids, epoch_ids, item_target_counts = [], [], []
        batch_input_tokens = batch_padding_tokens = batch_padding_input_tokens = batch_targets = 0
        active_epoch = None
        for _ in range(self.batch_size):
            row, mask_row, doc_row, region_row = [], [], [], []
            while len(row) < self.row_capacity:
                if self._emit_empty:
                    break
                self._fill()
                if self._emit_empty:
                    break
                if self.repeat and active_epoch is not None and self.buffer and self.buffer[0][0] != active_epoch:
                    break
                remaining = self.row_capacity - len(row)
                if self.packing_policy == "epoch_first" and self.repeat and not row and self.buffer:
                    best = 0
                else:
                    best = _best_fit_index((len(entry[2]) for entry in self.buffer), remaining)
                if best is None:
                    break
                item_epoch, index, ids, mask, regions = self.buffer.pop(best)
                active_epoch = item_epoch
                document = len(item_ids)
                row.extend(ids)
                mask_row.extend(mask)
                region_row.extend(regions)
                doc_row.extend([document] * len(ids))
                item_ids.append(index)
                epoch_ids.append(item_epoch)
                item_target_counts.append(sum(mask[1:]))
                self.emitted += 1
                self.packed_counts[index] += 1
            real_length = len(row)
            missing = self.row_capacity - real_length
            if missing:
                row.extend([self.bos_token] * missing)
                mask_row.extend([0] * missing)
                region_row.extend([REGION_IDS["ignore"]] * missing)
                doc_row.extend([-1] * missing)
            rows.append(row)
            masks.append(mask_row)
            region_rows.append(region_row)
            doc_rows.append(doc_row)
            batch_input_tokens += min(real_length, self.row_capacity - 1)
            batch_padding_tokens += missing
            batch_padding_input_tokens += max(self.row_capacity - 1 - real_length, 0)
            batch_targets += sum(mask_row[1:])
        if not item_ids and not self.repeat:
            raise StopIteration
        self._emit_empty = False
        self.input_tokens += batch_input_tokens
        self.padding_tokens += batch_padding_tokens
        self.padding_input_tokens += batch_padding_input_tokens
        self.supervised_targets += batch_targets
        self.emitted_batches += 1
        if sum(item_target_counts) != batch_targets:
            raise RuntimeError("SFT per-item supervision counts disagree with final targets")
        return PackedBatch(rows, masks, tuple(item_ids), tuple(epoch_ids),
                           tuple(item_target_counts), doc_rows, region_rows)

    def _packing_layout(self):
        """Fields that must agree when restoring a committed batch."""
        return {
            "dataset_size": len(self.dataset),
            "rank": self.rank,
            "world_size": self.world_size,
            "row_capacity": self.row_capacity,
            "batch_size": self.batch_size,
            "buffer_size": self.buffer_size,
            "repeat": self.repeat,
            "seed": self.seed,
            "packing_policy": self.packing_policy,
            "region_schema_version": REGION_SCHEMA_VERSION,
        }

    def state_dict(self):
        """State needed to resume at a committed batch boundary."""
        return {
            **self._packing_layout(),
            **({"data_binding": self.data_binding} if self.data_binding is not None else {}),
            **({"admission_fingerprint": self.prepared_examples.fingerprint}
               if self.bind_admission_plan and self.prepared_examples is not None else {}),
            "epoch": self.epoch,
            "epoch_position": self.epoch_position,
            "epoch_valid_count": self._epoch_valid_count,
            "empty_epoch_reported": self._empty_epoch_reported,
            "emit_empty": self._emit_empty,
            "cursor": self.cursor,
            "buffer": [(e, i, list(ids), list(mask), list(regions))
                       for e, i, ids, mask, regions in self.buffer],
            "rejected": dict(self.rejected),
            "rejection_records": list(self.rejection_records),
            "read_counts": dict(self.read_counts),
            "packed_counts": dict(self.packed_counts),
            "input_tokens": self.input_tokens,
            "padding_tokens": self.padding_tokens,
            "padding_input_tokens": self.padding_input_tokens,
            "supervised_targets": self.supervised_targets,
            "cropped_tokens": self.cropped_tokens,
            "emitted_batches": self.emitted_batches,
            "emitted": self.emitted,
            "fetched": self.fetched,
            "bad_cycle": self._bad_cycle,
        }

    def load_state_dict(self, state):
        expected = self._packing_layout()
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError("SFT packing state does not match this dataset or distributed layout")
        if state.get("data_binding") != self.data_binding:
            raise ValueError("SFT packed buffer has a different data, tokenizer or chat policy binding")
        fingerprint = (self.prepared_examples.fingerprint
                       if self.bind_admission_plan and self.prepared_examples is not None else None)
        if state.get("admission_fingerprint") != fingerprint:
            raise ValueError("SFT packed buffer has a different admission plan")
        buffer = state.get("buffer")
        if not isinstance(buffer, list) or len(buffer) > self.buffer_size:
            raise ValueError("SFT checkpoint contains an invalid packed buffer")
        epoch, position, cursor = (state.get(key) for key in ("epoch", "epoch_position", "cursor"))
        if (any(type(value) is not int or value < 0 for value in (epoch, position, cursor))
                or cursor < self.rank or (cursor - self.rank) % self.world_size
                or (self.repeat and cursor != self.rank)
                or (not self.repeat and (epoch or position or cursor >= len(self.dataset) + self.world_size))):
            raise ValueError("SFT checkpoint contains an invalid packed data cursor")
        buffered = set()
        for entry in buffer:
            if not isinstance(entry, (list, tuple)) or len(entry) != 5:
                raise ValueError("SFT checkpoint contains a malformed packed example")
            item_epoch, index, ids, mask, regions = entry
            if (type(item_epoch) is not int or item_epoch != epoch
                    or type(index) is not int or not 0 <= index < len(self.dataset)
                    or (not self.repeat and (index >= cursor or (index - self.rank) % self.world_size))
                    or index in buffered or self._supervision_error(ids, mask, regions)):
                raise ValueError("SFT checkpoint contains invalid packed example IDs, supervision mask or regions")
            buffered.add(index)
        self.cursor = state["cursor"]
        self.epoch = state["epoch"]
        self.epoch_position = state["epoch_position"]
        self._epoch_valid_count = state["epoch_valid_count"]
        self._empty_epoch_reported = state["empty_epoch_reported"]
        self._emit_empty = state["emit_empty"]
        self._local_order = self._make_local_order() if self.repeat else None
        if self.repeat and (position > len(self._local_order) or
                            len(buffered) > position):
            raise ValueError("SFT packed data cursor exceeds its rank-local epoch")
        self.buffer = [(e, i, list(ids), list(mask), list(regions)) for e, i, ids, mask, regions in buffer]
        self.rejected = Counter(state["rejected"])
        self.rejection_records = list(state["rejection_records"])
        self.read_counts = Counter({int(k): v for k, v in state["read_counts"].items()})
        self.packed_counts = Counter({int(k): v for k, v in state["packed_counts"].items()})
        self.input_tokens = state["input_tokens"]
        self.padding_tokens = state["padding_tokens"]
        self.padding_input_tokens = state["padding_input_tokens"]
        self.supervised_targets = state["supervised_targets"]
        self.cropped_tokens = state["cropped_tokens"]
        self.emitted_batches = state["emitted_batches"]
        self.emitted = state["emitted"]
        self.fetched = state["fetched"]
        self._bad_cycle = state["bad_cycle"]
