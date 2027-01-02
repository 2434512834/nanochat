"""Summarize Kineto Chrome traces without treating concurrent kernels as wall time."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def union_us(intervals):
    total = 0.0
    end = float("-inf")
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(stop, end)
    return total


def summarize(path):
    events = json.loads(Path(path).read_text(encoding="utf-8"))["traceEvents"]
    spans = defaultdict(list)
    names = defaultdict(Counter)
    counts = defaultdict(Counter)
    thread_regions = defaultdict(list)
    launch_origins = {}
    device_events = []
    for event in events:
        duration = event.get("dur")
        if event.get("ph") != "X" or duration is None:
            continue
        category = event.get("cat", "").lower()
        name = event["name"]
        start = event["ts"]
        correlation = event.get("args", {}).get("correlation")
        categories = []
        if category in {"kernel", "gpu_memcpy", "gpu_memset"}:
            categories.append("gpu")
            device_events.append((correlation, start, start + duration))
            if category == "kernel":
                categories.append("kernel")
                if "nccl" in name.lower():
                    categories.append("communication")
            elif category == "gpu_memcpy":
                categories.append("copies")
                for label, pattern in (("h2d", "htod"), ("d2h", "dtoh"), ("d2d", "dtod")):
                    if pattern in name.lower():
                        categories.append(label)
        if category in {"cuda_runtime", "cuda_driver"}:
            if "launch" in name.lower():
                categories.append("launches")
            if "graph" in name.lower() or "capture" in name.lower():
                categories.append("graph_api")
            if "synchronize" in name.lower():
                categories.append("synchronization")
            if correlation is not None:
                # CUPTI supplies a correlation ID across CPU runtime and device activity.
                launch_origins[correlation] = (event["pid"], event["tid"], start)
        # Kineto mirrors a host range as gpu_user_annotation on one or more
        # streams. Those mirrors are neither launch origins nor CPU durations.
        if category != "gpu_user_annotation" and name.startswith(
                ("audit.", "ProfilerStep#", "nanochat.train.", "nanochat.data.")):
            categories.append("regions")
            thread_regions[(event["pid"], event["tid"])].append((duration, start, start + duration, name))
        if name.startswith("nanochat.") or ("scaled_dot_product" in name or
                                           "flash_attn" in name or "_scaled_mm" in name):
            categories.append("dispatch_operators")
        for key in categories:
            spans[key].append((start, start + duration))
            names[key][name] += duration
            counts[key][name] += 1
    gpu = spans["gpu"]
    step_events = [event for event in events if event.get("ph") == "X" and
                   event.get("cat") != "gpu_user_annotation" and
                   event.get("name", "").startswith(("audit.profile_window", "ProfilerStep#"))]
    window = [(event["ts"], event["ts"] + event["dur"]) for event in step_events]
    if window and gpu:
        lo = min(s[0] for s in window)
        hi = max(s[1] for s in window)
        covered = union_us((max(start, lo), min(stop, hi)) for start, stop in gpu if stop > lo and start < hi)
        window_ms, covered_ms, gap_ms = (hi - lo) / 1000, covered / 1000, (hi - lo - covered) / 1000
    else:
        window_ms = covered_ms = gap_ms = None
    result = dict(profile_window_ms=window_ms, gpu_covered_in_window_ms=covered_ms,
                  gpu_uncovered_in_window_ms=gap_ms,
                  gpu_activity_available=bool(gpu),
                  diagnostic_kernels={name: count for name, count in counts["kernel"].items()
                                      if any(term in name.lower() for term in
                                             ("swiglu", "softcap", "scaled_mm", "flash_fwd", "flash_bwd"))},
                  h2d_kernel_overlap_ms=(union_us(spans["h2d"]) + union_us(spans["kernel"]) -
                                         union_us(spans["h2d"] + spans["kernel"])) / 1000)
    ordered_regions = {key: sorted(value) for key, value in thread_regions.items()}
    buckets = defaultdict(list)
    for correlation, begin, end in device_events:
        origin = launch_origins.get(correlation)
        label = "unattributed"
        if origin is not None:
            pid, tid, host_start = origin
            label = next((name for _, start, stop, name in ordered_regions.get((pid, tid), ())
                          if start <= host_start <= stop), "outside_markers")
        buckets[label].append((begin, end))
    result["gpu_by_launch_region"] = {
        name: dict(count=len(items), cumulative_ms=sum(end - begin for begin, end in items) / 1000,
                   union_ms=union_us(items) / 1000)
        for name, items in sorted(buckets.items())
    }
    for key in ("kernel", "gpu", "copies", "h2d", "d2h", "d2d", "communication", "launches",
                "graph_api", "synchronization", "regions", "dispatch_operators"):
        result[key] = dict(count=sum(counts[key].values()), cumulative_ms=sum(names[key].values()) / 1000,
                           union_ms=union_us(spans[key]) / 1000, top=[
                               dict(name=name, count=counts[key][name], cumulative_ms=time_us / 1000)
                               for name, time_us in names[key].most_common(20 if key == "kernel" else None)
                           ])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.trace), indent=2))
