"""Checkpoint evaluation and promotion gates."""

import hashlib
import json
import math
import subprocess
import sys


class GateRejected(ValueError):
    """A valid candidate missed a configured threshold."""


def improves(current, baseline):
    """Require a strict aggregate gain without sacrificing any domain."""
    if current["count"] != baseline["count"] or not baseline["domains"] or (
            current["domains"].keys() != baseline["domains"].keys()):
        raise ValueError("Incomparable development sets")
    for row in (current, baseline):
        if not all(0 <= v <= 1 for v in (row["accuracy"], *row["domains"].values())):
            raise ValueError("Invalid development score")
    return current["accuracy"] > baseline["accuracy"] and all(
        current["domains"][k] >= v for k, v in baseline["domains"].items())


def enforce_gates(name, training, gates):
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


def assess(gates, scores, previous):
    if len(scores) != len(gates) or not all(math.isfinite(v) and 0 <= v <= 1 for v in scores):
        raise ValueError("Invalid development scores")
    return all(
        v >= g["min_accuracy"] and (not previous or v + g["max_drop"] >= previous.get("best_scores", previous["scores"])[i])
        for i, (g, v) in enumerate(zip(gates, scores))
    )
