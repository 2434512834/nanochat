"""Aggregate completed D32 BASE trials, keeping CUDA and wall times separate."""

import argparse
import csv
import json
import statistics as st
from datetime import datetime, timedelta
from pathlib import Path

from scripts.ampere_bench import cv, write


def samples(path, offset="+0800"):
    if path is None:
        return []
    with path.open() as f:
        reader = csv.reader(f)
        next(reader)
        return [
            (
                datetime.strptime(t + offset, "%Y/%m/%d %H:%M:%S.%f%z").timestamp(),
                *(float(x.strip().split()[0]) for x in vals),
            )
            for t, *vals in reader
            if len(vals) == 4
        ]


def summary(folder, telemetry):
    result = json.loads((folder / "result.json").read_bytes())
    if result["status"] != "OK":
        return result
    phases = [json.loads(s) for s in (folder / "phases.jsonl").read_text().splitlines()]
    times = [r for r in phases if r["phase"] == "cuda_ms"]
    updates = json.loads((folder / "updates.json").read_bytes())
    if not times or len(updates) != len(times):
        raise ValueError(f"{folder} has missing updates")
    tokens = sum(u["nominal_tokens"] for u in updates)
    valid = sum(u["valid_targets"] for u in updates)
    dt = sum(u["step_seconds"] for u in updates)
    if any(u["graph_fallbacks"] or u["valid_targets"] <= 0 for u in updates):
        raise ValueError("Invalid training window")
    window = []
    for u in updates:
        end = datetime.fromisoformat(u["at_utc"])
        start = end - timedelta(seconds=u["step_seconds"])
        window.extend(
            t[1:] for t in telemetry if start.timestamp() < t[0] <= end.timestamp()
        )
    peaks = {
        k: max(e.get("max_" + k, 0) for e in phases) / 2**20
        for k in ("allocated", "reserved")
    }
    timing = {
        k + "_ms": st.mean(t[k] for t in times)
        for k in ("forward", "backward", "optimizer")
    }
    return {
        "chunk": result["chunk"],
        "status": "OK",
        "steps": len(updates),
        "tokens": tokens,
        "valid": valid,
        "allocated_mib": peaks["allocated"],
        "reserved_mib": peaks["reserved"],
        **timing,
        "optimizer_pct": timing["optimizer_ms"] * len(updates) / (10 * dt),
        "step_ms": dt * 1000 / len(updates),
        "input_tps": tokens / dt,
        "effective_tps": valid / dt,
        "cv_pct": cv([x["valid_targets"] / x["step_seconds"] for x in updates]),
        "mfu_pct": tokens / dt * 11779965072 / 312e12 * 100,
        "gpu_samples": len(window),
        "gpu_pct": st.mean(x[1] for x in window) if window else None,
        "watts": st.mean(x[2] for x in window) if window else None,
        "device_peak_mib": max((x[0] for x in window), default=None),
        "loss": updates[-1]["loss_nats_sum"] / updates[-1]["valid_targets"],
        "grad_norm": updates[-1]["optimizer_stats"]["global_grad_norm"],
        "bpb": result["bpb"],
    }


def compare(rows):
    baseline = next(r for r in rows if r["chunk"] == 0)
    if baseline["status"] != "OK":
        return
    for r in rows:
        if r["status"] != "OK":
            continue
        if any(r[k] != baseline[k] for k in ("valid", "tokens", "steps")):
            raise ValueError("Unequal supervision or input budget")
        r["saved_gib"] = (baseline["allocated_mib"] - r["allocated_mib"]) / 1024
        r["speed_delta_pct"] = 100 * (
            r["effective_tps"] / baseline["effective_tps"] - 1
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidates", nargs="+", type=Path, required=True)
    p.add_argument("--baseline-gpu", type=Path)
    p.add_argument("--candidate-gpu", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu-offset", default="+0800", help="nvidia-smi host UTC offset")
    args = p.parse_args()
    telemetry = samples(args.candidate_gpu, args.gpu_offset)
    rows = [summary(args.baseline, samples(args.baseline_gpu, args.gpu_offset))]
    rows.extend(summary(folder, telemetry) for folder in args.candidates)
    rows.sort(key=lambda r: r["chunk"])
    compare(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "summary.json", rows)
    with (args.output / "summary.csv").open("w", newline="") as f:
        table = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        table.writeheader()
        table.writerows(rows)
    for row in rows:
        print(
            " ".join(
                str(round(x, 4)) if isinstance(x, float) else str(x)
                for x in row.values()
            )
        )


if __name__ == "__main__":
    main()
