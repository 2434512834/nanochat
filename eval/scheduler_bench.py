"""In-process A/B measurements for existing ContinuousBatch policies."""

from hashlib import sha256
import json
from time import monotonic

import torch

from eval.infer_regression import distribution
from nanochat.continuous_batch import ContinuousBatch


def trial(engine, requests, batch_size, options, *, warmup, pressure=False, lifecycle=False):
    scheduler = ContinuousBatch(engine, batch_size, max_pending=max(len(requests), batch_size), **options)
    device = scheduler.device
    if pressure:
        capacity = max(len(prompt) + limit - 1 for prompt, limit in requests)
        scheduler.cache_budget = 2 * (scheduler.row_bytes * capacity + 4)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run(measure):
        tokens, arrivals, tick_times, forward_rows = {}, {}, [], []
        pre_end_peak = pool_peak = pending_peak = admissions = 0
        completed, cancelled, timeouts = {}, 0, 0
        max_ticks = sum(len(prompt) + limit for prompt, limit in requests) + len(requests)
        if measure and device.type == "cuda":
            sync()
            torch.cuda.reset_peak_memory_stats(device)
        previous_stats = dict(scheduler.stats)
        sync()
        started = monotonic()
        for i, (prompt, limit) in enumerate(requests):
            timeout = 1. if lifecycle and i == len(requests) - 1 else None
            submitted_at = started - 2 if timeout else started
            key = scheduler.submit(prompt, limit, submitted_at=submitted_at, timeout=timeout,
                                   min_new_tokens=limit)
            arrivals[key] = i
            tokens[key] = []

        def record(_module, args):
            forward_rows.append(args[0].size(0))

        hook = engine.model.register_forward_pre_hook(record) if measure else None
        errors = {}
        try:
            while scheduler.pending or scheduler.active:
                if len(tick_times) >= max_ticks:
                    raise RuntimeError("Scheduler stalled")
                pending_peak = max(pending_peak, len(scheduler.pending))
                pending = set(scheduler.pending)
                tick_start = monotonic()
                events = scheduler.tick()
                sync()
                tick_times.append(monotonic() - tick_start)
                failed = scheduler.take_errors()
                errors.update({arrivals[key]: reason for key, reason in failed.items()})
                timeouts += sum(reason == "Request timeout" for reason in failed.values())
                admissions += len(pending - scheduler.pending.keys() - failed.keys())
                for event in events:
                    tokens[event.request_id].append(event.token_id)
                    if event.finish_reason:
                        completed[arrivals[event.request_id]] = event
                if lifecycle and not cancelled and scheduler.active:
                    cancelled += scheduler.cancel(next(iter(scheduler.active)))
                pool_peak = max(pool_peak, scheduler.pooled_bytes)
                if measure:
                    pre_end_peak = max(pre_end_peak, scheduler._storages(
                        [r.cache for r in scheduler.active.values()]
                        + [c for bucket in scheduler.free.values() for c in bucket]))
        finally:
            if hook is not None:
                hook.remove()
        wall = monotonic() - started
        if not lifecycle and (errors or len(completed) != len(requests)):
            raise RuntimeError(f"Unexpected scheduler completion errors: {errors}")
        if lifecycle and (cancelled != 1 or timeouts != 1 or len(completed) != len(requests) - 2):
            raise RuntimeError("Cancellation/timeout did not release the request slots")
        if not measure:
            return None
        counts = {arrivals[key]: len(value) for key, value in tokens.items()}
        generated = sum(counts.values())
        row_metrics = [
            dict(request_id=key, queue_sec=event.queue_seconds, ttft_sec=event.time_to_first_token,
                 e2e_sec=event.elapsed_seconds, output_tokens=counts[key],
                 output_tokens_per_sec=counts[key] / event.elapsed_seconds,
                 tpot_sec=((event.elapsed_seconds - event.time_to_first_token) / (counts[key] - 1)
                           if counts[key] > 1 else None))
            for key, event in sorted(completed.items())
        ]
        outputs = {arrivals[key]: value for key, value in tokens.items() if arrivals[key] in completed}
        return dict(wall_sec=wall, output_tokens_per_sec=generated / wall,
                    requests_per_sec=len(completed) / wall, admissions_per_sec=admissions / wall,
                    rows=row_metrics, queue_peak=pending_peak, admitted=admissions,
                    cancelled=cancelled, timeouts=timeouts, errors=errors,
                    forward_batch=distribution(forward_rows),
                    batch_utilization=sum(forward_rows) / (len(forward_rows) * batch_size) if forward_rows else None,
                    tick_sec=distribution(tick_times), peak_pool_bytes=pool_peak,
                    sampled_resident_cache_bytes=pre_end_peak,
                    peak_allocated_bytes=(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None),
                    peak_reserved_bytes=(torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None),
                    scheduler_counters={key: value - previous_stats[key] for key, value in scheduler.stats.items()},
                    output_sha256=sha256(json.dumps(outputs, sort_keys=True).encode()).hexdigest())

    for _ in range(warmup):
        run(False)
    return run(True)


def benchmark_scheduler(engine, prompt, limit, trials, warmup):
    short = prompt[:max(1, len(prompt) // 4)]
    brief = max(2, limit // 4)
    cases = {
        "single": (1, [(prompt, limit)]),
        "uniform": (4, [(prompt, limit)] * 4),
        "mixed_prompt": (4, [(short, limit), (prompt, limit)] * 2),
        "mixed_output": (4, [(prompt, brief), (prompt, limit)] * 2),
        "burst": (4, [(prompt, limit)] * 12),
        "mixed": (4, [(prompt, limit), (short, brief), (short, limit), (prompt, brief)] * 2),
        "pressure": (4, [(prompt, limit)] * 6),
        "lifecycle": (2, [(prompt, limit)] * 4),
    }
    policies = {
        "default": {},
        "pool": {"pool_bytes": 32 << 20},
        "chunked": {"prefill_chunk_size": max(1, len(prompt) // 4)},
    }
    workloads = {}
    for name, (batch_size, requests) in cases.items():
        runs = {key: [] for key in policies}
        keys = list(policies)
        for repeat in range(trials):
            for key in keys[repeat % len(keys):] + keys[:repeat % len(keys)]:
                runs[key].append(trial(engine, requests, batch_size, policies[key], warmup=warmup,
                                       pressure=name == "pressure", lifecycle=name == "lifecycle"))
        if len({run["output_sha256"] for runs_for_policy in runs.values() for run in runs_for_policy}) != 1:
            raise RuntimeError(f"Greedy output differs across scheduler policies in {name}")
        workloads[name] = {
            "batch_size": batch_size, "requests": [(len(tokens), cap) for tokens, cap in requests],
            "request_set_sha256": sha256(json.dumps(requests).encode()).hexdigest(),
            "policies": {key: {
                "runs": samples,
                "output_tokens_per_sec": distribution([s["output_tokens_per_sec"] for s in samples]),
                "requests_per_sec": distribution([s["requests_per_sec"] for s in samples]),
                **{metric: distribution([row[metric] for s in samples for row in s["rows"]
                                         if row[metric] is not None])
                   for metric in ("ttft_sec", "tpot_sec", "queue_sec", "e2e_sec")},
            } for key, samples in runs.items()},
        }
    return {"policies": policies, "workloads": workloads,
            "note": ("Synchronized offline ticks, greedy fixed output lengths. Cache storage sampled between "
                     "ticks excludes transient scratch buffers. Tick time includes both host and device work.")}
