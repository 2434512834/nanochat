"""Aggregate only completed BF16 screens. Never merge operating points or failed runs."""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def times(values):
    return dict(step_ms=mean(values), p50_ms=median(values),
                p95_ms=sorted(values)[math.ceil(.95*len(values))-1],
                cv_pct=100*pstdev(values)/mean(values))


def synthetic(row):
    samples, config = row["samples"], row["config"]
    assert len(samples) == config["steps"]
    return dict(input_s=row["input_s"], supervised_s=row["effective_s"],
                seconds=row["seconds"], final_loss=samples[-1]["loss"],
                warmup_mib=row["warmup_peak_bytes"]/2**20, allocated_mib=row["peak_bytes"]/2**20,
                reserved_mib=row["reserved_bytes"]/2**20, min_free_mib=row["min_free_mib"],
                gpu_pct=row["gpu_percent"], cpu_pct=row["cpu_percent"],
                projection_update_norm=row["update_norm"],
                **times([s["ms"] for s in samples]),
                **{k+"_ms": mean(s[k] for s in samples) for k in ("forward", "backward", "optimizer")})


def real(root, tag, warmup):
    data = json.loads((root/f"{tag}.json").read_text())
    logs = list((root/"base_checkpoints"/tag/"run_records").rglob("events.jsonl"))
    if len(logs) != 1:
        raise ValueError(f"Expected one uninterrupted run for {tag}")
    updates = [x for x in records(logs[0]) if x["event"] == "update"]
    assert [x["step"] for x in updates] == list(range(1, data["steps"]+1))
    probes = [x["parameter_update_probe"] for x in updates if x["parameter_update_probe"] is not None]
    assert probes and all(probe["all_finite"] for probe in probes)
    measured = updates[warmup:]
    seconds = data["seconds"]
    match = re.search(r"allocated: ([\d.]+)MiB \| reserved: ([\d.]+)MiB", (root/f"{tag}.log").read_text())
    return (dict(input_s=sum(x["nominal_tokens"] for x in measured)/seconds,
                 supervised_s=sum(x["valid_targets"] for x in measured)/seconds,
                 seconds=seconds, bpb=data["bpb"], final_loss=updates[-1]["loss_per_target"],
                 sampled_updates=len(probes),
                 allocated_mib=float(match[1]), reserved_mib=float(match[2]),
                 final_grad_norm=updates[-1]["optimizer_stats"]["global_grad_norm"],
                 fetch_ms=mean(x["fetch_ns"] for x in measured)/1e6,
                 **times([1000*x["step_seconds"] for x in measured])),
            [x["valid_targets"] for x in updates])


def summarize(root):
    groups = defaultdict(list)
    same_inputs = {}
    for path in sorted(root.glob("*.jsonl")):
        for row in records(path):
            if "input_sha256" not in row:
                continue
            cfg = row["config"]
            key = (cfg["model"], cfg["length"], cfg["rows"] or cfg["batch"], row["seed"])
            if same_inputs.setdefault(key, row["input_sha256"]) != row["input_sha256"]:
                raise ValueError(f"Different input identity for {key}")
            groups[path.stem+"/"+row["mode"]].append(synthetic(row))
    target_counts = {}
    tags = [root/(tag+".json") for tag in ("clean4096", "reference4096", "compact2048", "reference2048")]
    for path in tags + sorted(root.glob("real[24]???-*.json")):
        if not path.exists():
            continue
        tag = path.stem
        screen = tag.startswith("real")
        group = tag.split("-")[0]+"/"+tag.split("-")[-1] if screen else tag
        item, counts = real(root, tag, 20 if screen else 1)
        key = ("2048" if "2048" in tag else "4096", screen)
        if target_counts.setdefault(key, counts) != counts:
            raise ValueError(f"Unmatched target counts for {tag}")
        groups[group].append(item)
    results = {}
    for name, trials in groups.items():
        values = {k: [t[k] for t in trials if t[k] is not None] for k in trials[0]}
        rates = values["input_s"]
        results[name] = dict(repeats=len(trials), repeat_cv_pct=100*pstdev(rates)/mean(rates),
                             medians={k:median(v) for k, v in values.items() if v},
                             trials=trials)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.directory), allow_nan=False, indent=2))
