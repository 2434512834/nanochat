"""Score unseen instruction cells, explicit intermediate strings and paired verbosity levels."""

import math
from collections import Counter, defaultdict
from itertools import pairwise, product

from data.zh_skills.crossed import AXES, trace
from data.zh_skills.specialists import style_metrics
from eval.zh_scoring import score_turn
from nanochat.training_routes.admission import parse_training_row


def score_process(row, completion, finish_reason):
    states = trace(row["source"], row["operations"], row["increment"])
    expected = {"steps": states, "answer": states[-1]}
    if parse_training_row(row["messages"][-1]["content"]) != expected:
        raise ValueError("Supervision does not match the operation trace")
    try:
        actual = parse_training_row(completion)
    except (ValueError, RecursionError):
        actual = {}
    steps = actual.get("steps")
    valid = (
        set(actual) == {"steps", "answer"}
        and isinstance(actual["answer"], str)
        and isinstance(steps, list)
        and len(steps) == len(states)
        and all(isinstance(step, str) for step in steps)
    )
    eos = finish_reason == "eos"
    matches = [
        bool(eos and valid and steps[i] == state) for i, state in enumerate(states)
    ]
    answer = eos and actual.get("answer") == states[-1]
    return {
        "correct": answer and all(matches),
        "format_valid": valid,
        "answer_correct": answer,
        "steps": matches,
        "first_invalid_step": matches.index(False) + 1 if False in matches else None,
    }


def _rate(flags):
    return {
        "n": len(flags),
        "hits": sum(flags),
        "rate": sum(flags) / len(flags) if flags else None,
    }


def _style_group(levels):
    if set(levels) != set(range(4)):
        raise ValueError("Expected exactly four verbosity levels per group")
    lengths = [len(levels[i]["completion"]) for i in range(4)]
    faithful = all(item["faithful"] for item in levels.values())
    decreasing = all(a > b for a, b in pairwise(lengths))
    matched = all(item["correct"] for item in levels.values())
    return {
        "lengths": lengths,
        "faithful": faithful,
        "decreasing": decreasing,
        "correct": matched and faithful and decreasing,
    }


def score(rows, predictions):
    """Require a one-to-one prediction set. Code review remains distinct from exact correctness."""
    observed = {}
    for pred in predictions:
        if (
            not isinstance(pred.get("completion"), str)
            or pred.get("finish_reason") not in ("eos", "length", "bos")
            or pred["id"] in observed
        ):
            raise ValueError("Invalid or duplicate prediction")
        observed[pred["id"]] = pred
    if (
        not rows
        or len(observed) != len(rows)
        or set(observed) != {r["id"] for r in rows}
    ):
        raise ValueError("Incomplete or mismatched predictions")
    by_task, cells, styles, axis = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(dict),
        defaultdict(dict),
    )
    details, process = [], []
    for row in rows:
        pred = observed[row["id"]]
        text, end = pred["completion"], pred["finish_reason"]
        task = row["task"]
        if task == "process":
            result = score_process(row, text, end)
            process.append(result)
        elif task == "style":
            level = row["verbosity_level"]
            bucket = styles[row["group_id"]]
            if type(level) is not int or level in bucket:
                raise ValueError("Invalid or duplicated verbosity level")
            checks = style_metrics(row, text)
            faithful = (
                end == "eos"
                and checks["fact_consistency"] is True
                and checks["literals_retained"]
            )
            result = dict(
                correct=faithful and checks["style_match"], faithful=faithful, **checks
            )
            bucket[level] = dict(completion=text, **result)
        else:
            result = score_turn(row, row["messages"][-1]["content"], pred)
        if result["correct"] is not None:
            by_task[task].append(result["correct"])
        if "axes" in row:
            key = tuple(row["axes"][label] for label in AXES)
            pair = axis[(row["pair"], row["skill"])]
            if key in pair:
                raise ValueError("Duplicate factorial cell")
            pair[key] = result["correct"]
            cells[row["skill"] + "/" + "".join(map(str, key))].append(result["correct"])
        details.append(
            dict(
                id=row["id"],
                task=task,
                skill=row["skill"],
                finish_reason=end,
                completion=text,
                **result,
            )
        )
    effects = defaultdict(list)
    for (_, skill), scores in axis.items():
        if set(scores) != set(product(range(2), repeat=3)):
            raise ValueError("Incomplete factorial design")
        for index, name in enumerate(AXES):
            for key in scores:
                if key[index] == 0:
                    other = key[:index] + (1,) + key[index + 1 :]
                    effects[f"{skill}/{name}"].append(
                        int(scores[other]) - int(scores[key])
                    )
    groups = [_style_group(levels) for levels in styles.values()]
    return {
        "tasks": {k: _rate(v) for k, v in by_task.items()},
        "cells": {k: _rate(v) for k, v in cells.items()},
        "paired_effects": {
            k: {"pairs": len(v), "mean_delta": sum(v) / len(v)}
            for k, v in effects.items()
        },
        "steps": [
            _rate(list(column))
            for column in zip(*(r["steps"] for r in process), strict=True)
        ],
        "final_without_process": sum(
            r["answer_correct"] and not r["correct"] for r in process
        ),
        "style": {
            k: _rate([g[k] for g in groups])
            for k in ("correct", "faithful", "decreasing")
        },
        "review": Counter(r["task"] for r in details if r["correct"] is None),
        "details": details,
    }


def retention(state):
    """Quantify peak-to-current forgetting, preserving the trainer's independent best metrics."""
    from nanochat.training_routes.continual import bounded

    contract = state["contract"]
    cfg = contract["config"]
    domains = cfg["domains"]
    minimum = bounded(cfg.get("min_ratio", 0.1), 0, 0.95)
    maximum = bounded(cfg.get("max_ratio", 0.4), minimum, 0.95)
    bounded(state["ratio"], minimum, maximum)
    if not state["history"]:
        raise ValueError("Missing continual history")
    stage = state["history"][-1]
    if (
        not domains
        or any(
            set(domains) != set(values)
            for values in (
                stage["start"],
                stage["end"],
                state["best"],
                contract["files"],
            )
        )
        or state["updates"] != stage["updates"]
        or type(state["updates"]) is not int
        or any(
            type(stage[k]) is not int or stage[k] < 0 for k in ("updates", "recoveries")
        )
    ):
        raise ValueError("Inconsistent continual stage or domain coverage")
    report = {}
    for name, policy in domains.items():
        anchor, end = state["best"][name], stage["end"][name]
        if anchor["sha256"] != contract["files"][name]["validation"]["sha256"]:
            raise ValueError("Changed validation benchmark")
        for metric in (anchor, end, stage["start"][name]):
            if (
                any(
                    type(metric[k]) not in (float, int) or not math.isfinite(metric[k])
                    for k in ("accuracy", "loss")
                )
                or not 0 <= metric["accuracy"] <= 1
                or metric["loss"] < 0
            ):
                raise ValueError("Expected finite accuracy and loss")
        drop, rise = anchor["accuracy"] - end["accuracy"], end["loss"] - anchor["loss"]
        if min(drop, rise) < 0:
            raise ValueError("Best metric is inconsistent with the final stage")
        max_drop = bounded(policy.get("max_drop", 0.05), 0, 1)
        max_rise = bounded(policy.get("max_loss_increase", 0.1), 0, 1e6)
        within = drop <= max_drop + 1e-9 and rise <= max_rise + 1e-9
        report[name] = {
            "accuracy_drop": drop,
            "loss_rise": rise,
            "within_limits": within,
            "stage_loss_change": end["loss"] - stage["start"][name]["loss"],
            "benchmark": anchor["sha256"],
        }
    return {
        "stage": stage["stage"],
        "updates": stage["updates"],
        "next_ratio": state["ratio"],
        "recoveries": stage["recoveries"],
        "domains": report,
    }
