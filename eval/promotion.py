"""Checkpoint evaluation and promotion gates."""

import hashlib
import json
import math
import subprocess
import sys


class GateRejected(ValueError):
    """A valid candidate missed a configured threshold."""


PREFERENCE_RULES = {
    "preference_accuracy": "min",
    "preference_win_rate": "min",
    "preference_tie_rate": "max",
    "preference_count": "min",
    "preference_decisive_count": "min",
}
_KTO_LABELS = ("kto_desirable", "kto_undesirable")
for _prefix in _KTO_LABELS:
    PREFERENCE_RULES.update({f"{_prefix}_win_rate": "min", f"{_prefix}_tie_rate": "max",
                             f"{_prefix}_count": "min", f"{_prefix}_decisive_count": "min"})


def preference_gates(gates=(), *, objective="dpo"):
    """Keep stricter custom thresholds and apply the formal minimums to legacy plans."""
    result = list(gates)
    prefixes = ("preference", *_KTO_LABELS) if objective == "kto" else ("preference",)
    for prefix in prefixes:
        for metric, value in (("win_rate", 0.6), ("tie_rate", 0.2), ("decisive_count", 3)):
            metric = f"{prefix}_{metric}"
            op = PREFERENCE_RULES[metric]
            if not any(g["split"] == "validation" and g["metric"] == metric and g["op"] == op
                       and (g["value"] >= value if op == "min" else g["value"] <= value) for g in gates):
                result.append(dict(split="validation", metric=metric, op=op, value=value))
    return result


# Only stages before instruction tuning may use a task-specific checkpoint metric
# in place of the development accuracy thresholds. Native gates still run first.
_PRETRAIN_METRICS = {
    "base": ("val_bpb", "max"),
    "indexer": ("attention_mass", "min"),
    "cpt": ("validation_loss_change", "max"),
    "context": ("validation_loss_change", "max"),
}


def validate_stage_promotion(rules, modes):
    if not isinstance(rules, dict) or not rules:
        raise ValueError("stage_promotion requires a nonempty map of stage rules")
    for mode, rule in rules.items():
        if mode not in modes or mode not in _PRETRAIN_METRICS:
            raise ValueError(f"Unsupported promotion stage: {mode}")
        if not isinstance(rule, dict) or set(rule) != {"metric", "op", "value"}:
            raise ValueError(f"Invalid promotion metric or direction for {mode}")
        metric = (rule["metric"], rule["op"])
        relative = mode == "base" and metric == ("val_bpb_change", "lt")
        if not relative and metric != _PRETRAIN_METRICS[mode]:
            raise ValueError(f"Invalid promotion metric or direction for {mode}")
        value = rule["value"]
        if (type(value) not in (float, int) or not math.isfinite(value)
                or (mode == "base" and (value > 0 if relative else value <= 0))
                or (mode == "indexer" and not 0 < value <= 1)):
            raise ValueError(f"Invalid promotion threshold for {mode}")


def assess_stage(mode, rule, checkpoint):
    """Read only the verified candidate, never a prior validation log or parent."""
    def measured(value):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Missing or invalid {mode} measurement for {rule['metric']}")
        return value

    if mode == "base":
        run = checkpoint.get("optimization_run") or {}
        details = checkpoint.get("validation_details") or {}
        observed = measured(checkpoint.get("val_bpb"))
        if (run.get("final_evaluation_complete") is not True
                or run.get("eligible_for_full_schedule_ranking") is not True
                or measured(details.get("bpb")) != observed
                or measured(details.get("scored_bytes")) == 0):
            raise ValueError("BASE promotion requires a complete final BPB evaluation")
        if rule["metric"] == "val_bpb_change":
            initial = details.get("initial_validation")
            if (not isinstance(initial, dict) or not initial.get("fingerprint")
                    or initial["fingerprint"] != checkpoint.get("validation_data_fingerprint")
                    or measured(initial.get("scored_bytes")) != details["scored_bytes"]
                    or measured(initial.get("bpb")) == 0):
                raise ValueError("BASE promotion requires a matching step-zero validation baseline")
            observed -= initial["bpb"]
    elif mode == "indexer":
        observed = measured(checkpoint.get("indexer_quality", {}).get("attention_mass"))
        if observed > 1:
            raise ValueError("Invalid attention mass")
    else:
        training = checkpoint.get("stage_training", {})
        before, after = [measured(training.get(point, {}).get("validation", {}).get("loss"))
                         for point in ("before", "after")]
        observed = after - before
    if rule["op"] == "lt":
        passed = observed < rule["value"]
    else:
        passed = observed <= rule["value"] if rule["op"] == "max" else observed >= rule["value"]
    return dict(rule, observed=observed, passed=passed)


def improves(current, baseline, *, protect_first_answer=False):
    """Require a strict aggregate gain without sacrificing any domain."""
    for row in (current, baseline):
        if (type(row.get("count")) is not int or row["count"] <= 0
                or not isinstance(row.get("domains"), dict) or not row["domains"]):
            raise ValueError("Incomparable development sets")
        if not all(type(v) in (float, int) and 0 <= v <= 1
                   for v in (row.get("accuracy"), *row["domains"].values())):
            raise ValueError("Invalid development score")
    if current["count"] != baseline["count"] or current["domains"].keys() != baseline["domains"].keys():
        raise ValueError("Incomparable development sets")
    if protect_first_answer:
        for row in (current, baseline):
            first = row.get("first_domains")
            if (not isinstance(first, dict) or first.keys() != row["domains"].keys()
                    or type(row.get("correction", {}).get("compared")) is not int
                    or row["correction"]["compared"] != row["count"]
                    or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in first.values())):
                raise ValueError("Missing or invalid first-answer scores")
        if any(current["first_domains"][k] < v for k, v in baseline["first_domains"].items()):
            return False
    return current["accuracy"] > baseline["accuracy"] and all(
        current["domains"][k] >= v for k, v in baseline["domains"].items())


def _preference_counts(name, scores, prefix):
    total, decisive = (scores.get(f"{prefix}_{key}") for key in ("count", "decisive_count"))
    wins, ties = (scores.get(f"{prefix}_{key}") for key in ("win_rate", "tie_rate"))
    if (type(total) is not int or type(decisive) is not int or not 0 <= decisive <= total or total <= 0
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (wins, ties))
            or ties != (total - decisive) / total or wins > decisive / total):
        raise GateRejected(f"{name} missing or inconsistent strict preference measurements for {prefix}")
    # evaluate_stage counts whole wins and credits half of each tie.
    win_count = round(wins * total)
    accuracy = scores.get(f"{prefix}_accuracy")
    if wins != win_count / total or (f"{prefix}_accuracy" in scores and (
            type(accuracy) not in (int, float) or accuracy != (win_count + 0.5 * (total - decisive)) / total)):
        raise GateRejected(f"{name} inconsistent preference counts or accuracy for {prefix}")
    return total, decisive, win_count


def enforce_gates(name, training, gates):
    if any(g["metric"] in PREFERENCE_RULES for g in gates):
        objective = training.get("objective", "dpo")
        gates = preference_gates(gates, objective=objective)
        scores = (training.get("after") or {}).get("validation", {})
        total = _preference_counts(name, scores, "preference")
        if objective == "kto":
            classes = [_preference_counts(name, scores, prefix) for prefix in _KTO_LABELS]
            if tuple(map(sum, zip(*classes, strict=True))) != total:
                raise GateRejected(f"{name} inconsistent KTO counts between head totals and labels")
    for gate in gates:
        split, metric, op, limit = (gate[key] for key in ("split", "metric", "op", "value"))
        value = (training.get("after") or {}).get(split, {}).get(metric)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"{name} did not report {split}.{metric}")
        if op == "max_increase":
            baseline = training.get("before", {}).get(split, {}).get(metric)
            if type(baseline) not in (float, int) or not math.isfinite(baseline):
                raise ValueError(f"{name} did not report a baseline for {split}.{metric}")
            value -= baseline
        passed = value >= limit if op == "min" else value <= limit
        if not passed:
            raise GateRejected(f"{name} failed gate {split}.{metric} ({op} {limit}, observed {value:.6g})")


def evaluate_dev(gate, directory, step, checkpoint_id, reports, baseline=None):
    report = reports / (hashlib.sha256(checkpoint_id.encode()).hexdigest() + ".json")
    command = [
        sys.executable,
        "-m",
        "eval.fixed_eval",
        "--checkpoint-dir",
        str(directory),
        "--step",
        str(step),
        "--suite",
        gate["suite"],
        "--suite-sha256",
        gate["sha256"],
        "--temperature",
        "0",
        "--max-new-tokens",
        str(gate.get("max_new_tokens", 64)),
        "--device-type",
        gate.get("device", "cpu"),
        "--output",
        str(report),
    ]
    if baseline:
        command.extend(["--compare-with", str(baseline), "--max-accuracy-drop", str(gate["max_drop"])])
        if "max_domain_drop" in gate:
            command.extend(["--max-domain-drop", str(gate["max_domain_drop"])])
    subprocess.run(command, check=True)
    result = json.loads(report.read_bytes())
    if result["model"]["checkpoint_id"] != checkpoint_id:
        raise ValueError("Model changed during evaluation")
    if baseline and (
        result["scoring"]["normalized"]["overall"]["accuracy"] < gate["min_accuracy"]
        or not result["paired_comparison"]["observed_threshold_passed"]
    ):
        raise ValueError(f"Development regression or accuracy below threshold: {report}")
    return report


def track_domains(gates, reports, previous):
    """Track per-suite domain maxima across promoted chat checkpoints only."""
    best, failures = {}, {}
    for index, (gate, domains) in enumerate(zip(gates, reports, strict=True)):
        if "max_domain_drop" not in gate:
            continue
        key = str(index)
        prior = previous.get("best_domains", {}).get(key) if previous else None
        if not domains or (previous and (not prior or prior.keys() != domains.keys())):
            raise ValueError("Missing or changed development domains")
        best[key] = {}
        for name, row in sorted(domains.items()):
            old = prior[name] if prior else row
            total = row["total"]
            if (type(total) is not int or total < 1 or total != old["total"]
                    or any(type(r["correct"]) is not int or not 0 <= r["correct"] <= total for r in (row, old))):
                raise ValueError("Invalid or changed domain counts")
            if (old["correct"] - row["correct"]) / total > gate["max_domain_drop"]:
                failures.setdefault(key, []).append(name)
            best[key][name] = dict(total=total, correct=max(old["correct"], row["correct"]))
    return best, failures


def assess(gates, scores, previous):
    if len(scores) != len(gates) or not all(type(v) in (float, int) and 0 <= v <= 1 for v in scores):
        raise ValueError("Invalid development scores")
    return all(
        v >= g["min_accuracy"] and (not previous or v + g["max_drop"] >= previous.get("best_scores", previous["scores"])[i])
        for i, (g, v) in enumerate(zip(gates, scores))
    )
