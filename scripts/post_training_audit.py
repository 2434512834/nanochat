"""Preflight verified responses and inspect standalone single-device post-training runs."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import torch

from data.parquet.quality import sha256_file
from nanochat.checkpoint_manager import (
    _verify_candidate_checkpoint,
    load_checkpoint_with_tokenizer,
)
from nanochat.checkpoint_resume import validate_optimizer_shard
from nanochat.training_routes.admission import read_jsonl_snapshot
from nanochat.training_routes.encoding import encode_row
from scripts.qwen4_teacher import check_pack
from scripts.stage_pipeline import verify_teachers
from scripts.validation.training_evidence import _state


def teacher_plan(folder, step, teacher):
    _, _, meta, tok = load_checkpoint_with_tokenizer(folder, step, "cpu", mmap=True)
    if tok.get_vocab_size() != 13000:
        raise ValueError("Expected the 13K student vocabulary")
    info = check_pack(teacher)
    capacity = meta["model_config"]["sequence_len"]
    reports = {}
    for split in ("train", "validation"):
        path = teacher / (split + ".jsonl")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != info[split]["sha256"]:
            raise ValueError("Teacher changed during verification")
        lengths, active = [], 0
        for row in read_jsonl_snapshot(raw, path):
            (pair,) = next(encode_row(row, "distill", tok, 2**31 - 1))
            lengths.append(len(pair[0]))
            active += sum(t != -100 for t in pair[1])
        reports[split] = {
            "rows": len(lengths),
            "max_length": max(lengths),
            "targets": active,
            "sha256": info[split]["sha256"],
        }
    needed = max(row["max_length"] for row in reports.values())
    if needed > capacity:
        raise ValueError(
            f"Need {needed} positions, student has {capacity}. No truncation allowed"
        )
    return {
        "source": meta["checkpoint_id"],
        "capacity": capacity,
        "tokenizer": meta["tokenizer"]["sha256"],
        "teacher": info["model"],
        "splits": reports,
    }


def check_objective(record, step):
    settings, objective = record["settings"], record["objective"]
    if step != settings["steps"] or not record.get("after"):
        raise ValueError("Expected the final evaluated checkpoint")
    for phase in ("before", "after"):
        scores = record[phase]["validation"]
        if any(
            type(v) not in (float, int) or not math.isfinite(v) for v in scores.values()
        ):
            raise ValueError("Nonfinite validation metric")
        if "loss" not in scores:
            raise ValueError("Validation loss missing")
    if objective == "rlvr":
        if settings["advantage"] != "grpo" or not settings.get("verifier"):
            raise ValueError("Expected a verified GRPO run")
        budget = record["budget"]
        for field in (
            "active_trajectories",
            "sampled_trajectories",
            "policy_tokens",
            "optimizer_update_tokens",
            "successful_updates",
        ):
            if type(budget[field]) is not int or budget[field] < 1:
                raise ValueError("No active policy supervision")
        if (
            budget["active_trajectories"] > budget["sampled_trajectories"]
            or budget["successful_updates"] != step * settings.get("policy_epochs", 1)
            or budget["active_trajectories"]
            < settings.get("min_active_trajectories", 1)
            or budget["optimizer_update_tokens"] < budget["policy_tokens"]
        ):
            raise ValueError("Inconsistent GRPO accounting")
    elif objective in {"dpo", "ipo", "simpo", "orpo", "kto"}:
        if settings.get("preference", "dpo") != objective:
            raise ValueError("Preference contract mismatch")
        if (
            objective in {"dpo", "ipo", "kto"}
            and record["reference"] != record["source"]
        ):
            raise ValueError("Reference policy differs from source")
        scores = record["after"]["validation"]
        if (
            not 0 <= scores["preference_decisive_count"] <= scores["preference_count"]
            or not scores["preference_count"]
        ):
            raise ValueError("Inconsistent preference counts")
    elif objective not in {"response_ce", "logits_kd"}:
        raise ValueError("Unsupported objective")


def check_progress(states, expected):
    """Inactive parameters may lag, but no counter may be rounded or run ahead."""
    latest = 0
    for state in states:
        value = state["step"]
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError("Invalid optimizer counter shape")
            value = value.item()
        if (
            type(value) not in (float, int)
            or not 0 < value <= expected
            or int(value) != value
        ):
            raise ValueError("Invalid optimizer counter")
        latest = max(latest, value)
    if latest != expected or expected <= 0:
        raise ValueError("Optimizer progress inconsistent with committed updates")


def audit(directory, step, *, teacher=None):
    final = _verify_candidate_checkpoint(directory, step, purpose="resume")
    record = final["stage_training"]
    check_objective(record, step)
    verify_teachers(record)
    source = record["source"]
    previous, _, parent, tok = load_checkpoint_with_tokenizer(
        source["checkpoint_dir"], source["step"], "cpu", mmap=True
    )
    if source["checkpoint_id"] != parent["checkpoint_id"] or final[
        "optimizer_ranks"
    ] != [0]:
        raise ValueError("Parent changed or checkpoint not single-rank")
    for split in ("train", "validation"):
        item = record["inputs"][split]
        if sha256_file(item["path"]) != item["sha256"]:
            raise ValueError("Training input changed")
    plan = None
    if teacher:
        if record["objective"] != "response_ce":
            raise ValueError("Teacher pack is only valid for response distillation")
        plan = teacher_plan(Path(source["checkpoint_dir"]), source["step"], teacher)
        if any(
            record["inputs"][k]["sha256"] != v["sha256"]
            for k, v in plan["splits"].items()
        ):
            raise ValueError("Teacher pack differs from recorded inputs")
    # Verify every committed interval. Sparse save intervals cannot establish each intermediate update.
    checkpoints = sorted(
        int(p.stem[5:]) for p in directory.glob("meta_*.json") if p.stem[5:].isdigit()
    )
    if not checkpoints or checkpoints[-1] != step:
        raise ValueError("Missing final step or extra checkpoint")
    intervals = []
    for index in checkpoints:
        meta, current, changed = _state(
            directory, index, "stage", previous, parent["tokenizer"]["sha256"]
        )
        stage = meta["stage_training"]
        if meta["stage_resume"]["completed"] != index or any(
            stage[k] != record[k]
            for k in ("objective", "inputs", "source", "settings", "reference")
        ):
            raise ValueError("Stage drift during training")
        if current.keys() != previous.keys() or any(
            current[k].shape != previous[k].shape for k in current
        ):
            raise ValueError("Model structure changed")
        _, opt, bound, _ = load_checkpoint_with_tokenizer(
            directory, index, "cpu", load_optimizer=True, mmap=True
        )
        if bound["checkpoint_id"] != meta["checkpoint_id"]:
            raise ValueError("Checkpoint changed during audit")
        validate_optimizer_shard(meta, opt)
        check_progress(
            opt["state"].values(), index * record["settings"].get("policy_epochs", 1)
        )
        delta = (
            torch.stack(
                [
                    (current[k].double() - previous[k].double()).norm()
                    for k in current
                    if current[k].is_floating_point()
                ]
            )
            .norm()
            .item()
        )
        if not 0 < delta < math.inf:
            raise ValueError("Missing finite weight update")
        intervals.append(
            {
                "step": index,
                "changed": changed,
                "delta_norm": delta,
                "optimizer_states": len(opt["state"]),
            }
        )
        previous = current
    return {
        "objective": record["objective"],
        "parent": parent["checkpoint_id"],
        "checkpoint": final["checkpoint_id"],
        "vocabulary": tok.get_vocab_size(),
        "intervals": intervals,
        "before": record["before"],
        "after": record["after"],
        "budget": record.get("budget"),
        "teacher_plan": plan,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    if a.preflight and not a.teacher:
        p.error("Preflight requires --teacher")
    report = (
        teacher_plan(a.directory, a.step, a.teacher)
        if a.preflight
        else audit(a.directory, a.step, teacher=a.teacher)
    )
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
