"""Read confirmed training completions for the legacy Bash launchers."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
from uuid import uuid4

from filelock import FileLock

from nanochat.checkpoint_manager import find_last_step
from nanochat.run_identity import _write_json_atomic
from scripts.chat_sft_core import validate_sft_final_eval_report


SERIES_FIELDS = ("depth", "model_dim", "num_params", "num_scaling_params", "num_iterations",
                 "tokens_trained", "param_data_ratio", "val_bpb", "core_score", "train_time_sec")
SCALING_FIELDS = ("flops_budget", "depth", "model_dim", "params_wte", "params_value_embeds",
                  "params_lm_head", "params_transformer", "params_scalars", "params_total",
                  "num_iterations", "tokens_trained", "val_bpb", "core_score", "train_time_sec")


def _completed_checkpoint(root, tag, stage):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", tag):
        raise ValueError("invalid model tag")
    directory = root / ("base_checkpoints" if stage == "base" else "chatsft_checkpoints") / tag
    step, rejected = find_last_step(directory, purpose="resume", return_details=True)
    if rejected:
        raise ValueError(f"{stage} has a rejected newer checkpoint")
    meta = json.loads((directory / f"meta_{step:06d}.json").read_text(encoding="utf-8"))
    identity = meta["run_identity"]
    if any(not re.fullmatch(r"[0-9a-f]{32}", identity[k]) for k in ("run_id", "attempt_id")):
        raise ValueError(f"{stage} checkpoint has an invalid attempt identity")
    log = directory / "run_records" / identity["run_id"] / identity["attempt_id"] / "events.jsonl"
    event = {}
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
    if (event.get("event") != "finished" or event.get("phase") != stage
            or event.get("step") != step or event.get("status") != "complete"
            or any(event.get(key) != identity[key] for key in ("run_id", "attempt_id"))):
        raise ValueError(f"{stage} did not finish at its verified checkpoint")
    if stage == "base":
        if (meta["training_schedule"]["num_iterations"] != step
                or meta["optimization_run"]["status"] != "complete"):
            raise ValueError("Base did not finish the scheduled number of updates")
    else:
        report = directory / f"sft_eval_{step:06d}.json"
        validate_sft_final_eval_report(json.loads(report.read_text(encoding="utf-8")),
                                       step, meta["checkpoint_id"])
    return step, meta, event


def _sweep_row(root, tag, depth, budget):
    step, meta, event = _completed_checkpoint(root, tag, "base")
    if meta["model_config"]["n_layer"] != depth:
        raise ValueError("sweep depth does not match the checkpoint model")
    if budget is not None and float(budget) != meta["user_config"]["target_flops"]:
        raise ValueError("sweep budget does not match the checkpoint schedule")
    if not event["final_evaluation_complete"]:
        raise ValueError("sweep requires a final validation report")
    bpb, core, seconds = (event[k] for k in ("validation_bpb", "core_score", "attempt_wall_seconds"))
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (bpb, core, seconds)):
        raise ValueError("sweep metrics must include finite validation BPB, CORE and runtime")
    batch = meta["training_schedule"]["total_batch_size"]
    if type(batch) is not int or batch <= 0 or event["total_batch_size"] != batch:
        raise ValueError("sweep effective batch size does not match the checkpoint")
    params = event["parameter_counts"]
    scaling = event["scaling_parameters"]
    if type(scaling) is not int or scaling <= 0:
        raise ValueError("invalid scaling parameter count")
    tokens = step * batch
    return {
        "flops_budget": budget, "depth": depth, "model_dim": meta["model_config"]["n_embd"],
        "num_params": params["total"], "num_scaling_params": scaling,
        "params_wte": params["wte"], "params_value_embeds": params["value_embeds"],
        "params_lm_head": params["lm_head"], "params_transformer": params["transformer_matrices"],
        "params_scalars": params["scalars"], "params_total": params["total"],
        "num_iterations": step, "tokens_trained": tokens, "param_data_ratio": tokens / scaling,
        "val_bpb": bpb, "core_score": core, "train_time_sec": seconds,
        "checkpoint_id": meta["checkpoint_id"], "run_dir": str(root.resolve()),
    }


def _write_results(directory, kind, *, tag=None, row=None):
    completed = directory / "completed"
    completed.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".results.lock")):
        if tag is not None:
            record = completed / f"{tag}.json"
            if not record.exists():
                _write_json_atomic(record, row)
        fields = SCALING_FIELDS if kind == "scaling" else SERIES_FIELDS
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in completed.glob("*.json")]
        rows.sort(key=lambda item: (float(item["flops_budget"] or 0), item["depth"]))
        temporary = directory / f".results-{uuid4().hex}.csv"
        try:
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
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
    for command in ("sync", "record"):
        sweep = subcommands.add_parser(command)
        sweep.add_argument("directory", type=Path)
        sweep.add_argument("kind", choices=("series", "scaling"))
        if command == "record":
            sweep.add_argument("root", type=Path)
            sweep.add_argument("tag")
            sweep.add_argument("depth", type=int)
            sweep.add_argument("--budget")
    args = parser.parse_args()
    try:
        if args.command == "checkpoint":
            step, _, _ = _completed_checkpoint(args.root, args.tag, args.stage)
            print(step)
        elif args.command == "sync":
            _write_results(args.directory, args.kind)
        else:
            row = _sweep_row(args.root, args.tag, args.depth, args.budget)
            _write_results(args.directory, args.kind, tag=args.tag, row=row)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"training result: {error}\n")


if __name__ == "__main__":
    main()
