"""Offline Qwen candidate screening. No promotion or model writes."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from nanochat.quantization.validation import pareto

KEYS = {
    "bpb_relative",
    "accuracy_drop",
    "eos_drop",
    "repeat_increase",
    "min_questions",
    "min_runs",
    "min_steps",
    "max_cv",
    "min_speed_gain",
    "max_prefill_drop",
    "min_peak_saving",
    "max_decode_drop",
}


def check_policy(policy):
    if (
        type(policy.get("version")) is not int
        or set(policy) != KEYS | {"version"}
        or policy["version"] != 1
    ):
        raise ValueError("Unknown gate schema")
    for key in KEYS:
        x = policy[key]
        if key in ("min_runs", "min_questions", "min_steps"):
            if type(x) is not int or x < 1:
                raise ValueError(key)
        elif type(x) not in (int, float) or not 0 <= x <= 1:
            raise ValueError(key)


def describe(xs):
    if not all(math.isfinite(x) and x > 0 for x in xs):
        raise ValueError("Invalid timing")
    return dict(
        n=len(xs),
        mean=mean(xs),
        median=median(xs),
        sd=stdev(xs) if len(xs) > 1 else None,
        cv=stdev(xs) / mean(xs) if len(xs) > 1 else None,
    )


def screen(before, after, base_runs, runs, p):
    check_policy(p)
    if before["identity"] != after["identity"]:
        raise ValueError("Incompatible experiments")
    if before["mode"] != "bf16" or not after["backends"]:
        raise ValueError("Missing baseline or backend")
    for item in (before, after):
        for split in ("test", "valid"):
            if (
                not all(math.isfinite(v) for v in item[split].values())
                or item[split]["bpb"] <= 0
            ):
                raise ValueError("Invalid quality measurements")
    b, a = before["probes"], after["probes"]
    if (a["legacy_total"], a["extra_total"]) != (b["legacy_total"], b["extra_total"]):
        raise ValueError("Incompatible probes")

    for row in (a, b):
        for name, total in (("legacy", "legacy_total"), ("independent", "extra_total")):
            if (
                type(row[name]) is not int
                or type(row[total]) is not int
                or not 0 <= row[name] <= row[total]
                or row[total] < 1
            ):
                raise ValueError("Invalid probe count")
        if any(not 0 <= row[name] <= 1 for name in ("eos", "repeat")):
            raise ValueError("Invalid generation rate")

    def accuracy(row):
        return (row["independent"] + row["legacy"]) / (
            row["legacy_total"] + row["extra_total"]
        )

    quality = dict(
        baseline=b["legacy"] > 0 and b["independent"] > 0,
        sufficient=a["extra_total"] + a["legacy_total"] >= p["min_questions"],
        bpb=all(
            after[key]["bpb"] <= before[key]["bpb"] * (1 + p["bpb_relative"])
            for key in ("valid", "test")
        ),
        accuracy=accuracy(a) >= accuracy(b) - p["accuracy_drop"],
        eos=a["eos"] >= b["eos"] - p["eos_drop"],
        repeat=a["repeat"] <= b["repeat"] + p["repeat_increase"],
    )
    speed = memory = None
    if min(len(base_runs), len(runs)) >= max(10, p["min_runs"]):
        peer = base_runs[0]
        for run in base_runs + runs:
            if (
                not all(
                    math.isfinite(x) and x > 0
                    for x in [run["decode"], run["prefill"], *run["seconds"]]
                )
                or any(
                    run[k]["peak"] <= 0 or not math.isfinite(run[k]["peak"])
                    for k in ("prefill_memory", "decode_memory")
                )
                or run["warmup"] < 100
                or run["steps"] < max(100, p["min_steps"])
                or len(run["seconds"]) != run["steps"]
                or any(
                    run[k] != peer[k] for k in ("steps", "warmup", "batch", "length")
                )
            ):
                raise ValueError("Unmatched timing protocol")
        d0, d1 = [describe([r["decode"] for r in group]) for group in (base_runs, runs)]
        stable = (
            max(
                d0["cv"],
                d1["cv"],
                *(
                    describe([r["prefill"] for r in group])["cv"]
                    for group in (base_runs, runs)
                ),
            )
            <= p["max_cv"]
        )
        ratio = d1["mean"] / d0["mean"]
        speed = (
            stable
            and ratio >= 1 + p["min_speed_gain"]
            and mean(r["prefill"] for r in runs)
            >= mean(r["prefill"] for r in base_runs) * (1 - p["max_prefill_drop"])
        )

        def peak(group):
            return max(
                max(r["prefill_memory"]["peak"], r["decode_memory"]["peak"])
                for r in group
            )

        memory = (
            stable
            and ratio >= 1 - p["max_decode_drop"]
            and peak(runs) <= peak(base_runs) * (1 - p["min_peak_saving"])
        )
    # Static screening cannot certify external regression, independence or serving isolation.
    return dict(
        checks=quality,
        speed=speed,
        memory=memory,
        status="FAIL"
        if not all(quality.values()) or (speed is False and memory is False)
        else "PARTIAL",
    )


def objective_gate(root, base, row, policy):
    folder = root / "main" / "raw"
    path = folder / (row["mode"] + ".json")
    if not path.exists():
        return None
    a, b = [json.loads(file.read_text()) for file in (folder / "bf16.json", path)]
    for ref, trial in ((base, a), (row, b)):
        if any(
            ref[key] != trial[key]
            for key in ("mode", "identity", "group", "backends", "torch", "device")
        ):
            raise ValueError("Incompatible objective trial")
        score = trial["objective"]
        if (
            len(score["rows"]) != score["total"]
            or not score["total"]
            or score["correct"] != sum(x["correct"] for x in score["rows"])
        ):
            raise ValueError("Invalid objective score")

    def signature(report):
        return [(x["prompt"], x["expected"]) for x in report["objective"]["rows"]]

    if signature(a) != signature(b):
        raise ValueError("Unpaired objective trials")
    n = a["objective"]["total"]
    return dict(
        accuracy=b["objective"]["correct"]
        >= a["objective"]["correct"] - policy["accuracy_drop"] * n,
        eos=b["objective"]["normal_end"]
        >= a["objective"]["normal_end"] - policy["eos_drop"] * n,
        count=n,
        sufficient=n >= policy["min_questions"],
        prepared=b["prepare_decode"],
    )


def summarize(root, policy, *, peak_budget=None, min_decode=None):
    for bound in (peak_budget, min_decode):
        if bound is not None and (not math.isfinite(bound) or bound <= 0):
            raise ValueError("Invalid search constraint")
    check_policy(policy)
    reports = {
        path.stem: json.loads(path.read_text())
        for path in (root / "raw").glob("*.json")
    }
    base = reports["bf16"]
    trials = {}
    metrics = []
    for name, row in sorted(reports.items()):
        if row["schema"] != 1 or any(
            row[k] != base[k] for k in ("identity", "device", "torch")
        ):
            raise ValueError("Incompatible experiment " + name)
        if name.startswith("trial-"):
            variant = name.split("-")[1]
            if (
                row["mode"] != ("fused" if variant == "gemv" else variant)
                or row["prepare_decode"] != (variant == "gemv")
                or row["group"] != 32
            ):
                raise ValueError("Unexpected trial recipe")
            trials.setdefault(variant, []).append(row["bench"][0])
        for item in row["bench"]:
            times = sorted(item["seconds"])
            results = {
                k: item[k]
                for k in (
                    "batch",
                    "length",
                    "steps",
                    "warmup",
                    "cold",
                    "ttft",
                    "decode",
                    "prefill",
                    "allocated",
                    "requests_s",
                    "end_to_end",
                )
            }
            results.update(
                label=name,
                load_s=row["load_s"],
                tpot=mean(times),
                peak=max(item[k]["peak"] for k in ("decode_memory", "prefill_memory")),
            )
            for q in (50, 95, 99):
                results[f"p{q}"] = times[math.ceil(q * len(times) / 100) - 1]
            metrics.append(results)
    with (root / "performance.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    summary = {}
    for variant, runs in trials.items():
        summary[variant] = {
            k: describe([run[k] for run in runs])
            for k in ("decode", "prefill", "end_to_end", "ttft", "requests_s")
        }
    rows = []
    gates = {}
    for name, row in reports.items():
        if "valid" in row:
            bench = row["bench"][0]
            rows.append(
                dict(
                    config=name,
                    split="development",
                    bpb=row["valid"]["bpb"],
                    bytes=row["unique_bytes"],
                    peak=max(
                        bench["prefill_memory"]["peak"], bench["decode_memory"]["peak"]
                    ),
                    decode=bench["decode"],
                )
            )
        if "test" in row and name != "bf16":
            gates[name] = screen(
                base, row, trials.get("bf16", []), trials.get(name, []), policy
            )
            extra = objective_gate(root, base, row, policy)
            gates[name]["objective"] = extra
            if extra is not None and not (
                extra["accuracy"] and extra["eos"] and extra["sufficient"]
            ):
                gates[name]["status"] = "FAIL"
    choices = pareto(rows)
    ref = next(r for r in rows if r["config"] == "bf16")
    viable = [
        r
        for r in choices
        if (peak_budget is None or r["peak"] <= peak_budget)
        and (min_decode is None or r["decode"] >= min_decode)
        and r["bpb"] <= ref["bpb"] * (1 + policy["bpb_relative"])
    ]

    def pick(key):
        if not viable:
            return None
        return min(viable, key=key)["config"]

    ranking = dict(
        quality=pick(lambda x: x["bpb"]),
        speed=pick(lambda x: -x["decode"]),
        memory=pick(lambda x: x["peak"]),
        balanced=pick(
            lambda x: (
                (x["bpb"] / ref["bpb"])
                * (x["peak"] / ref["peak"])
                * (ref["decode"] / x["decode"])
            )
        ),
    )
    return dict(
        version=1,
        policy=policy,
        trials=summary,
        gates=gates,
        validation_only=choices,
        screening=ranking,
        constraints=dict(peak_budget=peak_budget, min_decode=min_decode),
        production="NOT_VERIFIED",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--policy", type=Path, default=Path("configs/quantization/qwen_screen.json")
    )
    p.add_argument("--peak-budget", type=int)
    p.add_argument("--min-decode", type=float)
    args = p.parse_args()
    report = summarize(
        args.root,
        json.loads(args.policy.read_text()),
        peak_budget=args.peak_budget,
        min_decode=args.min_decode,
    )
    (args.root / "screen.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(report["screening"])
