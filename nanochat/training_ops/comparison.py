"""Descriptive, offline comparisons for run attempts and repeated evaluations."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import re
import statistics

from nanochat.experiment_comparison import _bootstrap_mean_interval


def _key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _first(record, *names):
    return next((record[name] for name in names if record.get(name) is not None), None)


def _present(value):
    if isinstance(value, str):
        return value.strip().lower() not in {"", "unknown", "not verified", "n/a", "none"}
    if isinstance(value, (list, dict)):
        return bool(value) and all(_present(item) for item in (value.values() if isinstance(value, dict) else value))
    return value is not None


def _has_digest(value):
    if isinstance(value, dict):
        return any(_has_digest(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_digest(v) for v in value)
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _controls(record, metrics):
    source = _first(record, "initial_model", "parent_checkpoint_id", "source_checkpoint")
    if isinstance(source, dict):
        source = _first(source, "checkpoint_id", "sha256", "model_id")
    count = dict(metrics, **{key: value for key, value in record.items()
                             if key in ("input_tokens", "supervised_tokens") and value is not None})
    return {
        "stage": record.get("stage"),
        "initial_model": source,
        "dataset_version": _first(record, "dataset_version", "data_sha256", "data_fingerprints"),
        "supervised_tokens": _first(count, "supervised_tokens", "committed_targets", "effective_supervised_tokens"),
        "input_tokens": _first(count, "input_tokens", "processed_input_tokens", "tokens_trained"),
        "budget": _first(record, "budget", "budget_tokens"),
        "protocol": _first(record, "protocol", "evaluation_protocol_sha256"),
        "sampling": record.get("sampling"),
        "hardware": record.get("hardware"),
        "tokenizer_version": _first(record, "tokenizer_version", "tokenizer_sha256"),
    }


def _missing(controls):
    absent = {key for key, value in controls.items() if not _present(value)}
    for key in ("dataset_version", "tokenizer_version"):
        # A matching directory or release nickname cannot prove byte identity.
        if not _has_digest(controls[key]):
            absent.add(key)
    for key in ("input_tokens", "supervised_tokens"):
        if type(controls[key]) is not int or controls[key] <= 0:
            absent.add(key)
    if not absent.intersection({"input_tokens", "supervised_tokens"}):
        if controls["supervised_tokens"] > controls["input_tokens"]:
            absent.add("supervised_tokens")
    for key in ("initial_model", "stage"):
        if not isinstance(controls[key], str):
            absent.add(key)
    for key in ("budget", "protocol", "hardware", "sampling"):
        if isinstance(controls[key], bool):
            absent.add(key)
    if type(controls["budget"]) in (int, float) and controls["budget"] <= 0:
        absent.add("budget")
    return sorted(absent)


def _statistics(values, *, independent):
    ordered = sorted(values)
    n = len(values)
    mean = statistics.mean(ordered)
    sd = statistics.stdev(ordered) if n > 1 else None
    coefficient = sd / abs(mean) if sd is not None and mean else None
    if coefficient is not None and not math.isfinite(coefficient):
        coefficient = None
    # Align P50/P90/P95 with the nearest-rank rule used in resource forecasts.
    quantiles = {f"p{p}": ordered[math.ceil(n * p / 100) - 1] for p in (50, 90, 95)}
    median = statistics.mean(ordered[(n - 1) // 2:n // 2 + 1])
    return dict(n=n, mean=mean, median=median, std=sd,
                coefficient_of_variation=coefficient, min=ordered[0], max=ordered[-1],
                bootstrap_95pct_mean_interval=(
                    _bootstrap_mean_interval(ordered, repeats=2000) if independent and n >= 3 else None),
                **quantiles)


def _normalize(record):
    if not isinstance(record, dict):
        raise ValueError("Expected a comparison record object")
    if record.get("fixture") or record.get("is_fixture") or record.get("test_fixture"):
        raise ValueError("fixture")
    status = str(record.get("status", "")).lower()
    decision = str(record.get("attempt_id", "")).startswith("decision-") and status in ("promoted", "rejected")
    if not decision and status not in ("complete", "completed"):
        raise ValueError("missing or incomplete terminal state")
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("missing metrics")
    measured = dict(metrics)
    if record.get("duration") is not None:
        measured.setdefault("attempt_seconds", record["duration"])
    # Crashes can leave unreleased reservations. Budget charges are distinct
    # from the effective token counts of completed optimizer updates.
    charges = record.get("budget_spent") or {}
    if not isinstance(charges, dict):
        raise ValueError("invalid budget charges")
    for name, value in charges.items():
        measured.setdefault(f"budget_consumed.{name}", value)
    numeric = {}
    for key, value in measured.items():
        if type(value) in (int, float):
            if not isinstance(key, str) or not key or not math.isfinite(value):
                raise ValueError("invalid or nonfinite metric")
            numeric[key] = value
    if not numeric:
        raise ValueError("no numeric metrics")
    run = record.get("run_id")
    question = _first(record, "question_id", "case_id")
    kind = record.get("measurement_kind", "inference" if decision or question is not None else "training")
    if kind not in ("training", "inference") or kind == "training" and question is not None:
        raise ValueError("invalid measurement_kind")
    if kind == "training" and (not isinstance(run, str) or not run.strip()):
        raise ValueError("training record needs run_id")
    model = _first(record, "checkpoint_id", "model_id")
    if kind == "inference" and (not isinstance(model, str) or not model.strip()):
        raise ValueError("inference record needs a model or checkpoint identity")
    if question is not None and (type(question) not in (int, str) or question == ""):
        raise ValueError("invalid question identity")
    seed = _first(record, "random_seed", "seed")
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer")
    config = _first(record, "configuration", "effective_config") or {}
    if not isinstance(config, dict):
        raise ValueError("invalid configuration")
    seeds = {"seed", "random_seed", "model_seed", "sft_shuffle_seed"}
    effective = {key: value for key, value in config.items() if key not in seeds}
    if record.get("hyperparameters"):
        params = record["hyperparameters"]
        if not isinstance(params, dict):
            raise ValueError("invalid hyperparameters")
        effective["hyperparameters"] = {k: v for k, v in params.items() if k not in seeds}
    controls = _controls(record, numeric)
    missing = _missing(controls)
    if not effective:
        missing.append("configuration")
    if kind == "training" and seed is None:
        missing.append("random_seed")
    # Incomplete training provenance never provides evidence for pooling seeds.
    group = dict(controls=controls, configuration=effective, measurement_kind=kind,
                 source_fingerprint=record.get("source_fingerprint"))
    if kind == "training":
        if missing:
            group["isolated_run"] = run
        unit = seed
    else:
        group.update(model=model, per_question=question is not None)
        unit = question
    return dict(group=group, key=_key(group), unit=unit, missing=missing, metrics=numeric,
                run=run, attempt=record.get("attempt_id"), seed=seed)


def _summarize(group, rows):
    units = defaultdict(list)
    for row in rows:
        units[row["unit"]].append(row["metrics"])
    training = group["measurement_kind"] == "training"
    question_level = group.get("per_question", False)
    missing = rows[0]["missing"]
    metrics = defaultdict(list)
    # Repeated seeds, questions, and whole-suite reruns each get one vote.
    for repeated in units.values():
        for name in sorted(set().union(*repeated)):
            metrics[name].append(statistics.mean(row[name] for row in repeated if name in row))
    result = dict(group, missing=missing, measurements=len(rows), repeated_measurements=len(rows) - len(units),
                  run_ids=sorted({r["run"] for r in rows if isinstance(r["run"], str)}),
                  attempt_ids=sorted({r["attempt"] for r in rows if isinstance(r["attempt"], str)}),
                  seeds=sorted({r["seed"] for r in rows if r["seed"] is not None}),
                  units=len(units),
                  unit=("training_seed" if training and rows[0]["seed"] is not None else "training_run" if training
                        else "question" if question_level else "model"),
                  metrics={key: _statistics(values, independent=training and not missing and len(values) == len(units))
                           for key, values in metrics.items()})
    if question_level:
        ids = sorted(_key(q) for q in units)
        result["question_set_sha256"] = hashlib.sha256(_key(ids).encode()).hexdigest()
        result["questions"] = len(ids)
    return result


def _differences(first, current):
    keys = sorted(first.keys() | current.keys())
    return {key: {"baseline": first.get(key), "candidate": current.get(key)}
            for key in keys if key not in first or key not in current or _key(first[key]) != _key(current[key])}


def _comparison(base, candidate, index):
    differences = _differences(base["controls"], candidate["controls"])
    config = _differences(base["configuration"], candidate["configuration"])
    limitations = {f"missing.{name}" for name in base["missing"] + candidate["missing"]}
    limitations.update(f"different.{field}" for field in differences)
    for key in ("source_fingerprint", "measurement_kind", "unit", "question_set_sha256", "seeds"):
        if base.get(key) != candidate.get(key):
            limitations.add(f"different.{key}")
    if len(config) > 1:
        limitations.add("multiple_configuration_changes")
    changes = {}
    for name in sorted(base["metrics"].keys() & candidate["metrics"].keys()):
        if any(item["metrics"][name]["n"] != item["units"] for item in (base, candidate)):
            limitations.add(f"incomplete_metric.{name}")
        initial, value = (item["metrics"][name]["mean"] for item in (base, candidate))
        delta = value - initial
        ratio = delta / abs(initial) if initial else None
        if not math.isfinite(delta) or ratio is not None and not math.isfinite(ratio):
            raise ValueError(f"Unrepresentable change in {name}")
        changes[name] = dict(baseline=initial, candidate=value, absolute=delta, relative=ratio)
    if not changes:
        limitations.add("no_shared_metrics")
    return dict(baseline=0, candidate=index, limits=sorted(limitations),
                controls_match=not limitations, control_differences=differences,
                configuration_changes=config, changes=changes)


def compare(records):
    """Compare cohorts in input order. Never rank runs or approve a promotion."""
    entries, excluded = [], []
    for index, row in enumerate(records):
        try:
            entries.append((index, _normalize(row)))
        except (TypeError, ValueError, OverflowError) as exc:
            excluded.append(dict(index=index, reason=str(exc)))
    terminal = Counter((row["run"], _key(row["group"]["controls"]["stage"]))
                       for _, row in entries if row["group"]["measurement_kind"] == "training")
    groups = defaultdict(list)
    for index, row in entries:
        group = row["group"]
        if (group["measurement_kind"] == "training"
                and terminal[(row["run"], _key(group["controls"]["stage"]))] > 1):
            excluded.append(dict(index=index, reason="ambiguous completed attempts for one training run"))
        else:
            groups[row["key"]].append(row)
    cohorts = [_summarize(rows[0]["group"], rows) for rows in groups.values()]
    return dict(baseline=0 if cohorts else None, cohorts=cohorts,
                comparisons=[_comparison(cohorts[0], row, index) for index, row in enumerate(cohorts) if index],
                excluded=excluded, interpretation="descriptive only")
