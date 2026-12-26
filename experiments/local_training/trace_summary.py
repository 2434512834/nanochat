"""Attribute per-launch CUDA time to the innermost correlated operator and training phase."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import ijson


def events(path):
    with path.open("rb") as stream:
        yield from ijson.items(stream, "traceEvents.item", use_float=True)


def analyze(folder):
    path = folder / "trace.json"
    ops, intervals = {}, []
    host, sync = Counter(), Counter()
    for item in events(path):
        cat, name = item.get("cat"), item.get("name", "")
        if cat in ("cpu_op", "user_annotation"):
            ops[item["args"].get("External id")] = (name, item["ts"])
        if cat == "user_annotation" and name.startswith("nanochat."):
            phase = name.split(".")[-1]
            intervals.append((item["ts"], item["ts"] + item["dur"], phase))
            host[phase] += item["dur"] / 1000
        if cat == "cuda_runtime" and "Synchronize" in name:
            sync[name] += item["dur"] / 1000
    launches, gpu = Counter(), defaultdict(Counter)
    for item in events(path):
        if item.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        op, when = ops.get(item.get("args", {}).get("External id"), ("unattributed", -1))
        phase = next((s for a, b, s in intervals if a <= when <= b), "other")
        kernel = item["name"]
        if kernel in ("_indexed", "_select", "_selected_backward") or kernel.startswith("fmha_cutlass"):
            op = kernel.split("_bf16")[0]
        launches[op] += 1
        gpu[op][phase] += item["dur"] / 1000
    wall = json.loads((folder / "summary.json").read_text())["step_seconds_p50"] * 1000
    rows = sorted(gpu, key=lambda key: sum(gpu[key].values()), reverse=True)
    return dict(step_ms=wall, host_ms=host, sync_ms=sync, device_ms={
        key: dict(gpu[key], launches=launches[key], total=sum(gpu[key].values()),
                  pct_of_step=100*sum(gpu[key].values())/wall) for key in rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({p.parent.name: analyze(p) for p in args.folders}, indent=2))
