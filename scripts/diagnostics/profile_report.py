"""
Summarize nanochat JSONL training profiles.

The profile writer records one JSON event per line. This script turns those
events into either a compact summary or a CSV table for plotting train curves
without depending on wandb.
"""

import argparse
import csv
import io
import json
import math
import statistics
import sys
from pathlib import Path

from tasks.eval_artifacts import atomic_write_text, ensure_distinct_paths, validate_output_target

SUMMARY_SCHEMA = "nanochat.profile_report.v1"

CSV_COLUMNS = [
    "source",
    "event",
    "ts",
    "phase",
    "model_tag",
    "device_type",
    "world_size",
    "step",
    "total_steps",
    "progress",
    "batch_tokens",
    "grad_accum_steps",
    "loss",
    "raw_loss",
    "lrm",
    "dt_sec",
    "data_wait_sec",
    "compute_time_sec",
    "prefetch_queue_utilization",
    "prefetch_queue_utilization_mean",
    "host_process_rss_bytes",
    "host_available_memory_bytes",
    "tok_per_sec",
    "total_training_time_sec",
    "total_training_flops",
    "epoch",
    "val_bpb",
    "min_val_bpb",
    "best_step",
    "train_loss_ema",
    "early_stop_bad_evals",
    "early_stop_triggered",
    "stop_reason",
    "core_metric",
    "rl_method",
    "process_reward_mode",
    "reward",
    "outcome_accuracy",
    "process_verification_score",
    "effective_signal_rate",
    "sampled_response_tokens",
    "pass@1",
    "eval_records",
]


def read_profile(path):
    records = []
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: profile records must be JSON objects")
            records.append(record)
    return records


def step_records(records, *, min_step=None):
    # RLVR emits `update` rather than a language-model loss `train_step`.
    # Treat both as progress records so the same JSONL report tool can show
    # SFT/base throughput and RL reward curves.
    steps = [record for record in records if record.get("event") in {"train_step", "update"}]
    if min_step is None:
        return steps
    return [
        record for record in steps
        if (step := as_int(record.get("step"))) is not None and step >= min_step
    ]


def latest_run_records(records):
    """Select the newest run from an append-only profile record stream."""
    starts = [index for index, record in enumerate(records) if record.get("event") == "run_start"]
    return list(records[starts[-1] :]) if starts else list(records)


def as_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def as_int(value):
    number = as_float(value)
    if number is None:
        return None
    return int(number)


def numeric_values(records, key):
    values = []
    for record in records:
        number = as_float(record.get(key))
        if number is not None:
            values.append(number)
    return values


def first_numeric(records, key):
    for record in records:
        number = as_float(record.get(key))
        if number is not None:
            return number
    return None


def last_numeric(records, key):
    for record in reversed(records):
        number = as_float(record.get(key))
        if number is not None:
            return number
    return None


def first_value(records, key):
    for record in records:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def last_value(records, key):
    for record in reversed(records):
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def unique_values(records, key):
    values = []
    seen = set()
    for record in records:
        value = record.get(key)
        if value in (None, ""):
            continue
        text = str(value)
        if text not in seen:
            values.append(text)
            seen.add(text)
    return values


def phase_name(records):
    phases = unique_values(records, "phase")
    if not phases:
        return None
    if len(phases) == 1:
        return phases[0]
    return "mixed:" + ",".join(phases)


def stats(records, key):
    values = numeric_values(records, key)
    if not values:
        return {
            f"{key}_mean": None,
            f"{key}_median": None,
            f"{key}_max": None,
        }
    return {
        f"{key}_mean": sum(values) / len(values),
        f"{key}_median": statistics.median(values),
        f"{key}_max": max(values),
    }


def summarize_records(records, source=None, *, min_step=None):
    train_steps = step_records(records, min_step=min_step)
    step_numbers = [as_int(record.get("step")) for record in train_steps]
    step_numbers = [step for step in step_numbers if step is not None]

    first_loss = first_numeric(train_steps, "loss")
    last_loss = last_numeric(train_steps, "loss")
    loss_values = numeric_values(train_steps, "loss")
    val_bpb_values = numeric_values(records, "val_bpb")
    min_val_bpb_values = numeric_values(records, "min_val_bpb")
    total_time = last_numeric(records, "total_training_time_sec")
    if total_time is None:
        total_times = numeric_values(records, "total_training_time_sec")
        total_time = max(total_times) if total_times else None

    summary = {
        "source": str(source) if source is not None else None,
        "phase": phase_name(records),
        "model_tag": first_value(records, "model_tag"),
        "rl_method": first_value(records, "rl_method"),
        "process_reward_mode": first_value(records, "process_reward_mode"),
        "device_type": first_value(records, "device_type"),
        "world_size": first_value(records, "world_size"),
        "run_count": sum(1 for record in records if record.get("event") == "run_start"),
        "event_count": len(records),
        "step_count": len(train_steps),
        "first_step": step_numbers[0] if step_numbers else None,
        "last_step": step_numbers[-1] if step_numbers else None,
        "min_step": min(step_numbers) if step_numbers else None,
        "max_step": max(step_numbers) if step_numbers else None,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "min_loss": min(loss_values) if loss_values else None,
        "loss_delta": (last_loss - first_loss)
        if first_loss is not None and last_loss is not None
        else None,
        "total_training_time_sec": total_time,
        "peak_memory_bytes": last_numeric(records, "peak_memory_bytes"),
        "last_val_bpb": val_bpb_values[-1] if val_bpb_values else None,
        "min_val_bpb": min(min_val_bpb_values or val_bpb_values)
        if (min_val_bpb_values or val_bpb_values)
        else None,
        "best_step": last_numeric(records, "best_step"),
        "last_train_loss_ema": last_numeric(records, "train_loss_ema"),
        "core_metric": last_numeric(records, "core_metric"),
        "last_reward": last_numeric(train_steps, "reward"),
        "last_outcome_accuracy": last_numeric(train_steps, "outcome_accuracy"),
        "last_process_verification_score": last_numeric(train_steps, "process_verification_score"),
        "early_stop_triggered": any(
            record.get("early_stop_triggered") is True for record in records
        ),
        "stop_reason": last_value(records, "stop_reason"),
    }
    summary.update(stats(train_steps, "tok_per_sec"))
    summary.update(stats(train_steps, "data_wait_sec"))
    summary.update(stats(train_steps, "compute_time_sec"))
    summary.update(stats(train_steps, "prefetch_queue_utilization"))
    summary.update(stats(train_steps, "host_process_rss_bytes"))
    summary.update(stats(train_steps, "dt_sec"))
    summary.update(stats(train_steps, "batch_tokens"))
    summary.update(stats(train_steps, "reward"))
    summary.update(stats(train_steps, "outcome_accuracy"))
    summary.update(stats(train_steps, "process_verification_score"))
    summary.update(stats(train_steps, "effective_signal_rate"))
    return summary


def build_report(paths, *, min_step=None):
    profiles = []
    for path in paths:
        records = latest_run_records(read_profile(path))
        profiles.append(summarize_records(records, source=str(path), min_step=min_step))
    return {
        "schema": SUMMARY_SCHEMA,
        "profiles": profiles,
    }


def csv_rows_for_paths(paths, *, min_step=None):
    rows = []
    for path in paths:
        records = latest_run_records(read_profile(path))
        context = {
            "phase": phase_name(records),
            "model_tag": first_value(records, "model_tag"),
            "device_type": first_value(records, "device_type"),
            "world_size": first_value(records, "world_size"),
        }
        for record in step_records(records, min_step=min_step):
            row = dict.fromkeys(CSV_COLUMNS, "")
            row.update(context)
            row["source"] = str(path)
            for column in CSV_COLUMNS:
                if column in record:
                    row[column] = record[column]
            rows.append(row)
    return rows


def write_csv(rows, fileobj):
    writer = csv.DictWriter(fileobj, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)


def csv_text(rows):
    buffer = io.StringIO()
    write_csv(rows, buffer)
    return buffer.getvalue()


def fmt(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) >= 1000:
            return f"{value:,.2f}"
        return f"{value:.6g}"
    return str(value)


def summary_text(report):
    lines = []
    for profile in report["profiles"]:
        lines.append(f"source: {profile['source']}")
        lines.append(
            "  "
            f"phase={fmt(profile['phase'])} "
            f"model_tag={fmt(profile['model_tag'])} "
            f"steps={fmt(profile['step_count'])} "
            f"range={fmt(profile['first_step'])}->{fmt(profile['last_step'])}"
        )
        lines.append(
            "  "
            f"loss={fmt(profile['first_loss'])}->{fmt(profile['last_loss'])} "
            f"delta={fmt(profile['loss_delta'])} "
            f"min={fmt(profile['min_loss'])}"
        )
        lines.append(
            "  "
            f"tok/sec mean={fmt(profile['tok_per_sec_mean'])} "
            f"median={fmt(profile['tok_per_sec_median'])} "
            f"max={fmt(profile['tok_per_sec_max'])}"
        )
        lines.append(
            "  "
            f"val_bpb last={fmt(profile['last_val_bpb'])} "
            f"min={fmt(profile['min_val_bpb'])} "
            f"time_sec={fmt(profile['total_training_time_sec'])}"
        )
        lines.append(
            "  "
            f"data_wait_sec median={fmt(profile['data_wait_sec_median'])} "
            f"compute_time_sec median={fmt(profile['compute_time_sec_median'])} "
            f"prefetch_queue_utilization mean={fmt(profile['prefetch_queue_utilization_mean'])} "
            f"peak_memory_bytes={fmt(profile['peak_memory_bytes'])}"
        )
        if profile.get("rl_method"):
            lines.append(
                "  "
                f"rl_method={fmt(profile['rl_method'])} "
                f"process_reward_mode={fmt(profile['process_reward_mode'])} "
                f"reward mean={fmt(profile['reward_mean'])} "
                f"outcome mean={fmt(profile['outcome_accuracy_mean'])} "
                f"process mean={fmt(profile['process_verification_score_mean'])}"
            )
    return "\n".join(lines)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Summarize nanochat JSONL training profiles")
    parser.add_argument(
        "profiles", nargs="+", help="JSONL profile files written by --profile-jsonl"
    )
    parser.add_argument(
        "--format", choices=["summary", "json", "csv"], default="summary", help="output format"
    )
    parser.add_argument(
        "--min-step", type=int, help="first measured step; exclude earlier compile and warmup steps"
    )
    parser.add_argument(
        "--output", type=str, default="", help="write output to this file instead of stdout"
    )
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON output")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing report atomically"
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.min_step is not None and args.min_step < 0:
        parser.error("--min-step must be non-negative")
    paths = {f"profile input {index}": path for index, path in enumerate(args.profiles)}
    if args.output:
        paths["report output"] = args.output
    try:
        ensure_distinct_paths(paths)
        if args.output:
            validate_output_target(args.output, overwrite=args.overwrite)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.format == "csv":
        text = csv_text(csv_rows_for_paths(args.profiles, min_step=args.min_step))
    else:
        report = build_report(args.profiles, min_step=args.min_step)
        if args.format == "json":
            indent = 2 if args.pretty else None
            text = json.dumps(report, ensure_ascii=False, indent=indent, sort_keys=True)
        else:
            text = summary_text(report)
    if args.output:
        atomic_write_text(
            args.output,
            text + ("" if text.endswith("\n") else "\n"),
            overwrite=args.overwrite,
        )
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
