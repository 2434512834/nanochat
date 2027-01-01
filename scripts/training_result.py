"""Read confirmed training completions for the Bash launchers."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
from uuid import uuid4

from filelock import FileLock

from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
from nanochat.checkpoint_selection import resolve_checkpoint
from nanochat.model_stats import LEGACY_FLOPS_ESTIMATE, TRAINING_FLOPS_ESTIMATES
from nanochat.run_identity import _write_json_atomic
from nanochat.training_routes.admission import parse_training_row


ATTEMPT_FIELDS = ("attempt_updates", "attempt_tokens", "attempt_wall_seconds", "attempt_tokens_per_second")
SERIES_FIELDS = ("depth", "model_dim", "num_params", "num_scaling_params", "num_iterations",
                 "tokens_trained", "param_data_ratio", "val_bpb", "core_score", "train_time_sec", *ATTEMPT_FIELDS)
SCALING_FIELDS = ("flops_budget", "depth", "model_dim", "params_wte",
                  "params_lm_head", "params_transformer", "params_scalars", "params_total",
                  "num_iterations", "tokens_trained", "val_bpb", "core_score", "train_time_sec", *ATTEMPT_FIELDS)


def _model_tag(tag):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", tag):
        raise ValueError("invalid model tag")
    return tag


def _select_completed_checkpoint(root, tag, stage):
    return resolve_checkpoint(root / CHECKPOINT_FAMILIES[stage], source=stage,
                              purpose="inference", model_tag=tag)


def _finished_event(selection, stage):
    step, meta, directory = selection.step, selection.metadata, selection.directory
    identity = (meta.get("optimization_run") or {}).get("finalized_by") or meta["run_identity"]
    if any(not re.fullmatch(r"[0-9a-f]{32}", identity[k]) for k in ("run_id", "attempt_id")):
        raise ValueError(f"{stage} checkpoint has an invalid attempt identity")
    log = directory / "run_records" / identity["run_id"] / identity["attempt_id"] / "events.jsonl"
    event = {}
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            event = parse_training_row(line)
    allowed_statuses = {"complete", "early_stopped"} if stage == "sft" else {"complete"}
    if (event.get("event") != "finished" or event.get("phase") != stage
            or type(event.get("step")) is not int or event["step"] != step or event.get("status") not in allowed_statuses
            or any(event.get(key) != identity[key] for key in ("run_id", "attempt_id"))):
        raise ValueError(f"{stage} did not finish at its verified checkpoint")
    return event


def _completed_checkpoint(root, tag, stage):
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint

    selected = _select_completed_checkpoint(root, tag, stage)
    if _verify_candidate_checkpoint(selected.directory, selected.step, purpose="resume") != selected.metadata:
        raise ValueError(f"{stage} final checkpoint changed during result inspection")
    return selected.step, selected.metadata, _finished_event(selected, stage)


def _sweep_row(root, tag, depth, budget):
    step, meta, event = _completed_checkpoint(root, tag, "base")
    if meta.get("user_config", {}).get("model_tag", tag) != tag:
        raise ValueError("sweep tag does not match the checkpoint")
    if type(depth) is not int or depth < 1 or meta["model_config"]["n_layer"] != depth:
        raise ValueError("sweep depth does not match the checkpoint model")
    if budget is not None:
        target = float(budget)
        if (isinstance(budget, bool) or not math.isfinite(target) or target <= 0
                or target != meta["user_config"]["target_flops"]):
            raise ValueError("sweep budget does not match the checkpoint schedule")
    if event["final_evaluation_complete"] is not True:
        raise ValueError("sweep requires a final validation report")
    bpb, core, seconds = (event[k] for k in ("validation_bpb", "core_score", "attempt_wall_seconds"))
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (bpb, core, seconds)):
        raise ValueError("sweep metrics must include finite validation BPB, CORE and runtime")
    schedule = meta["training_schedule"]
    batch = schedule["total_batch_size"]
    if (type(batch) is not int or batch <= 0 or type(event["total_batch_size"]) is not int
            or event["total_batch_size"] != batch):
        raise ValueError("sweep effective batch size does not match the checkpoint")
    params = event["parameter_counts"]
    scaling = event["scaling_parameters"]
    groups = ("wte", "lm_head", "transformer_matrices", "scalars")
    if (type(scaling) is not int or scaling <= 0
            or any(type(params[key]) is not int or params[key] < 0 for key in (*groups, "total"))
            or params["total"] != sum(params[key] for key in groups)
            or scaling != params["lm_head"] + params["transformer_matrices"]):
        raise ValueError("invalid scaling parameter count")
    tokens = step * batch
    updates = event.get("attempt_updates")
    attempt_tokens = event.get("nominal_tokens")
    if (type(updates) is not int or not 0 <= updates <= step or type(attempt_tokens) is not int
            or attempt_tokens != updates * batch or seconds <= 0):
        raise ValueError("invalid sweep attempt duration or token counts")
    compute = {}
    if "flops_estimate" in schedule:
        formula = schedule["flops_estimate"]
        planned = schedule.get("planned_flops")
        actual = event.get("modeled_training_flops")
        if (formula not in TRAINING_FLOPS_ESTIMATES or event.get("flops_estimate") != formula
                or type(planned) is not int or type(actual) not in (int, float)
                or not 0 < actual <= planned or (budget is not None and planned > target)):
            raise ValueError("Sweep FLOPs do not match the checkpoint budget")
        compute = dict(flops_estimate=formula, planned_flops=planned, modeled_training_flops=actual)
    return {
        "flops_budget": budget, "depth": depth, "model_dim": meta["model_config"]["n_embd"],
        "num_params": params["total"], "num_scaling_params": scaling,
        "params_wte": params["wte"],
        "params_lm_head": params["lm_head"], "params_transformer": params["transformer_matrices"],
        "params_scalars": params["scalars"], "params_total": params["total"],
        "num_iterations": step, "tokens_trained": tokens, "param_data_ratio": tokens / scaling,
        "val_bpb": bpb, "core_score": core, "train_time_sec": seconds if updates == step else None,
        "attempt_updates": updates, "attempt_tokens": attempt_tokens, "attempt_wall_seconds": seconds,
        "attempt_tokens_per_second": attempt_tokens / seconds,
        "checkpoint_id": meta["checkpoint_id"], "run_dir": str(root.resolve()), **compute,
    }


def _verified_row(path, kind, *, depth=None, budget=None):
    """Rebuild the record from its checkpoint and final event before reuse."""
    if path.is_symlink():
        raise ValueError(f"linked sweep record: {path}")
    saved = parse_training_row(path.read_text(encoding="utf-8"))
    if (not isinstance(saved.get("run_dir"), str) or not Path(saved["run_dir"]).is_absolute()
            or "depth" not in saved or "flops_budget" not in saved):
        raise ValueError(f"invalid sweep record: {path}")
    if depth is None:
        depth, budget = saved["depth"], saved["flops_budget"]
    if (kind == "scaling") != (budget is not None):
        raise ValueError(f"mismatched sweep kind or budget: {path}")
    expected = _sweep_row(Path(saved["run_dir"]), path.stem, depth, budget)
    # Do not let Python's True == 1 or a truncated row masquerade as an exact replay.
    comparison = expected
    if not set(saved).intersection(ATTEMPT_FIELDS) and expected["attempt_updates"] == expected["num_iterations"]:
        comparison = {key: value for key, value in expected.items() if key not in ATTEMPT_FIELDS}
    if (saved != comparison or any(type(saved[k]) is not type(v) for k, v in comparison.items())):
        raise ValueError(f"inconsistent sweep record: {path}")
    return expected


def _write_results(directory, kind, *, tag=None, row=None):
    completed = directory / "completed"
    completed.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".results.lock")):
        rows = {path.stem: _verified_row(path, kind) for path in completed.glob("*.json")}
        formulas = {item.get("flops_estimate", LEGACY_FLOPS_ESTIMATE) for item in rows.values()}
        if tag is not None:
            formulas.add(row.get("flops_estimate", LEGACY_FLOPS_ESTIMATE))
        if len(formulas) > 1:
            raise ValueError("Sweep results require a common FLOPs estimate")
        if tag is not None:
            if (kind == "scaling") != (row["flops_budget"] is not None):
                raise ValueError("mismatched sweep kind or budget")
            if tag in rows and rows[tag] != row:
                raise ValueError(f"conflicting sweep completion: {tag}")
            if tag not in rows:
                _write_json_atomic(completed / f"{tag}.json", row)
                rows[tag] = row
        fields = SCALING_FIELDS if kind == "scaling" else SERIES_FIELDS
        if any("flops_estimate" in item for item in rows.values()):
            fields += ("flops_estimate", "planned_flops", "modeled_training_flops")
        ordered = sorted(rows.values(), key=lambda item: (float(item["flops_budget"] or 0), item["depth"]))
        temporary = directory / f".results-{uuid4().hex}.csv"
        try:
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(ordered)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, directory / "results.csv")
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    checkpoint = subcommands.add_parser("checkpoint")
    checkpoint.add_argument("root", type=Path)
    checkpoint.add_argument("tag")
    checkpoint.add_argument("stage", choices=("base", "sft"))
    for command in ("sync", "record", "verify"):
        sweep = subcommands.add_parser(command)
        sweep.add_argument("directory", type=Path)
        sweep.add_argument("kind", choices=("series", "scaling"))
        if command == "record":
            sweep.add_argument("root", type=Path)
        if command != "sync":
            sweep.add_argument("tag", type=_model_tag)
            sweep.add_argument("depth", type=int)
            sweep.add_argument("--budget")
    args = parser.parse_args()
    try:
        if args.command == "checkpoint":
            print(_select_completed_checkpoint(args.root, args.tag, args.stage).step)
        elif args.command == "sync":
            _write_results(args.directory, args.kind)
        elif args.command == "verify":
            _verified_row(args.directory / "completed" / f"{args.tag}.json", args.kind,
                          depth=args.depth, budget=args.budget)
        else:
            row = _sweep_row(args.root, args.tag, args.depth, args.budget)
            _write_results(args.directory, args.kind, tag=args.tag, row=row)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.exit(2, f"training result: {error}\n")


if __name__ == "__main__":
    main()
