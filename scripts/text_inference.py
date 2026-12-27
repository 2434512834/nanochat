"""Offline text inference, cache validation and bounded scheduler experiments."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import statistics
import torch
from eval.text_suite import load, config, atomic, sync
from eval.infer_bench import percentile
from nanochat.agent.inference import offline
from nanochat.continuous_batch import ContinuousBatch
from nanochat.engine import Engine
from nanochat.generation_config import unique_generation_fields


def distribution(xs):
    mean = statistics.mean(xs)
    sd = statistics.pstdev(xs)
    return dict(
        mean=mean,
        std=sd,
        cv=sd / mean if mean else None,
        p50=percentile(xs, 0.5),
        p95=percentile(xs, 0.95),
        p99=percentile(xs, 0.99),
    )


def generate(engine, prompt, limit, settings):
    scheduler = ContinuousBatch(engine, 1)
    scheduler.submit(engine.tokenizer.render_next_turn(prompt), limit, **settings)
    events = []
    while scheduler.pending or scheduler.active:
        events.extend(scheduler.tick())
        if scheduler.errors:
            raise ValueError(next(iter(scheduler.errors.values())))
    ids = [e.token_id for e in events]
    if events[-1].finish_reason in ("eos", "bos"):
        ids.pop()
    return dict(
        text=engine.tokenizer.decode(ids),
        finish_reason=events[-1].finish_reason,
        events=[asdict(e) for e in events],
    )


def batch(engine, path):
    for line in path.read_bytes().splitlines():
        try:
            r = json.loads(line, object_pairs_hook=unique_generation_fields)
            if not isinstance(r, dict):
                raise ValueError("Expected a request object")
            prompt = r.pop("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Invalid prompt")
            n = r.pop("num_samples", 1)
            if type(n) is not int or not 1 <= n <= 32:
                raise ValueError("Invalid candidate count")
            limit = r.pop("max_new_tokens", 32)
            seed = r.pop("seed", 42)
            if type(seed) is not int:
                raise ValueError("Invalid seed")
            yield dict(
                candidates=[
                    generate(engine, prompt, limit, dict(r, seed=seed + i))
                    for i in range(n)
                ]
            )
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            yield dict(error=str(exc))


def validate(engine):
    model = engine.model
    dev = model.get_device()
    ids = engine.tokenizer.render_next_turn("请复制：春雨🌧️ABC")
    x = torch.tensor([ids], device=dev)
    reference = model(x)
    scheduler = ContinuousBatch(engine, 2)
    rows = []
    for span in [1, 7, len(ids)]:
        cache = scheduler._cache(1, len(ids))
        parts = []
        for piece in x.split(span, dim=1):
            parts.append(model(piece, kv_cache=cache))
        y = torch.cat(parts, dim=1)
        d = (y - reference).abs()
        rows.append(
            dict(
                chunk=span,
                position=cache.validate_layout(),
                max_abs=d.max().item(),
                max_rel=(d / reference.abs().clamp_min(1e-12)).max().item(),
                greedy=(y.argmax(-1) == reference.argmax(-1)).float().mean().item(),
            )
        )
        torch.testing.assert_close(y, reference)
        cache.reset()
        assert cache.validate_layout() == 0
    prefix = Engine(model, engine.tokenizer, prefix_cache_bytes=1 << 22)

    def greedy(e, **kw):
        return [
            s.token_ids[0]
            for s in e.generate_steps(
                ids, temperature=0, enable_tools=False, max_tokens=12, **kw
            )
        ]

    expected = greedy(engine)
    for _ in range(2):
        if greedy(prefix, cache_scope="validation") != expected:
            raise ValueError("Prefix mismatch")
    if not prefix.prefix_cache.hits:
        raise ValueError("Prefix not exercised")
    for pool in [0, 1 << 21]:
        s = ContinuousBatch(engine, 2, pool_bytes=pool, prefill_chunk_size=7)
        for _ in range(2):
            keys = [s.submit(ids, 12) for _ in range(2)]
            actual = defaultdict(list)
            while s.pending or s.active:
                for e in s.tick():
                    actual[e.request_id].append(e.token_id)
            if s.errors or any(actual[k] != expected for k in keys):
                raise ValueError("Greedy mismatch")
    if model.config.compute_dtype != "float32":
        return dict(
            cached=rows,
            greedy=expected,
            prefix_hits=prefix.prefix_cache.hits,
            train="not_verified",
        )
    try:
        model.train()
        train = model(x)
        torch.testing.assert_close(train, reference)
    finally:
        model.eval()
    return dict(
        cached=rows,
        greedy=expected,
        prefix_hits=prefix.prefix_cache.hits,
        train_max_abs=(train - reference).abs().max().item(),
    )


def shapes(scale):
    if scale == "full":
        return itertools.product(
            [32, 128, 512, 1024, 2048, 4096, 8192, 12288],
            [32, 128, 256, 512],
            [1, 2, 4, 8, 16],
            [1, 2, 4, 8, 16, 32],
        )
    if scale == "standard":
        return [
            (32, 32, 1, 1),
            (128, 128, 2, 4),
            (512, 256, 4, 8),
            (1024, 512, 8, 16),
            (2048, 32, 16, 32),
        ]
    return [(32, 32, 1, 1), (128, 32, 4, 8)]


def profile(engine, shape, pool, repeats, warmup):
    length, limit, batch_size, concurrency = shape
    dev = engine.model.get_device()
    if length + limit > engine.context_policy.runtime_max_len:
        return dict(status="context_limit")
    s = ContinuousBatch(
        engine, batch_size, max_pending=max(concurrency, batch_size), pool_bytes=pool
    )
    start = sync(dev)
    seed = engine.tokenizer.encode("离线固定负载，测试输入。")
    ids = ([engine.tokenizer.get_bos_token_id()] + seed * (length // len(seed) + 1))[
        :length
    ]
    tokenization = sync(dev) - start
    if dev.type == "cuda":
        if (
            s.row_bytes * (length + limit) * batch_size * 4 + pool
        ) > torch.cuda.mem_get_info(dev)[0]:
            return dict(status="cache_budget")
        torch.cuda.reset_peak_memory_stats(dev)
    first, gaps, end, wait, wall, pre, decode = [], [], [], [], [], [], []
    allocations = []
    peak = 0
    trace = []
    for epoch in range(-warmup, repeats):
        start = sync(dev)
        for _ in range(concurrency):
            s.submit(ids, limit, min_new_tokens=limit, submitted_at=start)
        previous = {}
        sequence = []
        pretime = dectime = 0.0
        while s.pending or s.active:
            t = sync(dev)
            events = s.tick()
            now = sync(dev)
            if s.errors:
                raise RuntimeError(str(s.errors))
            if not events:
                raise RuntimeError("Scheduler stalled")
            peak = max(
                peak, sum(s._bytes(r.cache) for r in s.active.values()) + s.pooled_bytes
            )
            if events[0].request_id in previous:
                dectime += now - t
            else:
                pretime += now - t
            for e in events:
                k = e.request_id
                sequence.append((k % concurrency, e.token_id))
                if epoch >= 0:
                    if k not in previous:
                        first.append(now - start)
                        wait.append(e.queue_seconds)
                    else:
                        gaps.append(now - previous[k])
                    if e.finish_reason:
                        end.append(now - start)
                previous[k] = now
        if len(sequence) != concurrency * limit:
            raise ValueError("Wrong generation count")
        if epoch >= 0:
            wall.append(sync(dev) - start)
            pre.append(pretime)
            decode.append(dectime)
            allocations.append(
                torch.cuda.memory_allocated(dev) if dev.type == "cuda" else None
            )
        if trace and trace != sequence:
            raise ValueError("Greedy drift")
        trace = sequence
    import hashlib

    n = concurrency * repeats
    total = sum(wall)
    stats = dict(s.stats)
    stats["reuse_rate"] = stats["hits"] / (stats["hits"] + stats["allocations"])
    s.clear_pool()
    return dict(
        status="ok",
        ttft=distribution(first),
        itl=distribution(gaps),
        tpot=statistics.mean(gaps),
        latency=distribution(end),
        queue=distribution(wait),
        native_tokenization_seconds=tokenization,
        wall=distribution(wall),
        prefill_s=n * length / sum(pre),
        decode_s=n * (limit - 1) / sum(decode),
        total_tokens_s=n * (length + limit) / total,
        output_s=n * limit / total,
        requests_s=n / total,
        cache_sampled_bytes=peak,
        cache=stats,
        allocated_at_end=allocations,
        peak_allocated=torch.cuda.max_memory_allocated(dev)
        if dev.type == "cuda"
        else None,
        peak_reserved=torch.cuda.max_memory_reserved(dev)
        if dev.type == "cuda"
        else None,
        generated=n * limit,
        failure_rate=0,
        trace=hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
    )


def performance_gate(rows, policy):
    """Relative changes for identical token traces, never auto-promote a smoke run."""
    if set(policy) != {"max_slowdown", "max_peak_growth", "max_cv"} or any(
        type(v) not in (float, int) or not 0 <= v <= 1 for v in policy.values()
    ):
        raise ValueError("Expected fractional performance limits")
    result = []
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        if a["shape"] != b["shape"] or a["pool"] or not b["pool"]:
            raise ValueError("Unpaired configurations")
        if a["status"] != "ok" or b["status"] != "ok":
            result.append(dict(shape=a["shape"], status="unavailable"))
            continue
        if a["trace"] != b["trace"]:
            raise ValueError("Token drift")
        speed = b["output_s"] / a["output_s"] - 1
        peak = (
            b["peak_allocated"] / a["peak_allocated"] - 1
            if a["peak_allocated"]
            else None
        )
        stable = max(a["wall"]["cv"], b["wall"]["cv"]) <= policy["max_cv"]
        regression = speed < -policy["max_slowdown"] or (
            peak is not None and peak > policy["max_peak_growth"]
        )
        status = (
            "unstable"
            if not stable
            else "regression"
            if regression
            else "within_limits"
        )
        result.append(
            dict(shape=a["shape"], status=status, speed_change=speed, peak_change=peak)
        )
    return result


@torch.no_grad()
def main():
    offline()
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["validate", "bench", "batch", "isn-bench"])
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--scale", choices=["smoke", "standard", "full"], default="smoke")
    p.add_argument("--prompt", default="请把ABC复制给我")
    p.add_argument("--max-understanding-tokens", type=int, default=32)
    p.add_argument("--max-execution-tokens", type=int, default=32)
    a = p.parse_args()
    c = config(a.config)
    engine, info = load(c["model"], c["device"])
    if a.action == "isn-bench":
        from experiments.eval_instruction_normalization import bench
        from nanochat.reasoning.gpu_two_stage import InstructionRuntime
        if c["repeats"] < 10 or engine.model.get_device().type != "cuda":
            raise ValueError("ISN benchmarking needs CUDA and at least ten repeats")
        results = {}
        for name in ("two-pass-reference", "two-pass-gpu-resident"):
            runtime = InstructionRuntime(engine, name)
            results[name] = bench(lambda observe=None: runtime.generate(
                a.prompt, max_understanding_tokens=a.max_understanding_tokens,
                max_execution_tokens=a.max_execution_tokens, observe=observe), c["repeats"])
        atomic(a.output, dict(model=info, prompt=a.prompt, repeats=c["repeats"], modes=results))
        return
    if a.action == "batch":
        if a.output.exists():
            raise FileExistsError(a.output)
        atomic(
            a.output,
            "".join(
                json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                for r in batch(engine, a.input)
            ),
        )
        return
    root = a.output
    if a.action == "validate":
        atomic(
            root / "inference_correctness.json", dict(model=info, **validate(engine))
        )
        return
    if any(
        type(c[k]) is not int or c[k] < (0 if k == "warmup" else 1)
        for k in ("warmup", "repeats", "pool_bytes")
    ):
        raise ValueError("Expected valid warmup, repeats and pool_bytes")
    rows = []
    table = "|input/output/batch/concurrency|pool B|output tok/s|KV allocations|copy B|\n|---|---|---|---|---|\n"
    for shape in shapes(a.scale):
        trace = None
        for pool in (0, c["pool_bytes"]):
            try:
                result = profile(engine, shape, pool, c["repeats"], c["warmup"])
            except torch.cuda.OutOfMemoryError:
                result = dict(status="oom", oom=1)
            if result["status"] == "ok":
                if trace and result["trace"] != trace:
                    raise ValueError("Pool changes token sequence")
                trace = result["trace"]
                table += f"|{shape}|{pool}|{result['output_s']:.2f}|{result['cache']['allocations']}|{result['cache']['copy_bytes']}|\n"
            rows.append(dict(shape=shape, pool=pool, **result))
    atomic(
        root / "inference_benchmark.json",
        dict(scale=a.scale, model=info, config=c, rows=rows),
    )
    atomic(
        root / "memory_profile.json",
        [
            {
                k: v
                for k, v in r.items()
                if k
                in (
                    "shape",
                    "pool",
                    "cache",
                    "peak_allocated",
                    "peak_reserved",
                    "cache_sampled_bytes",
                    "allocated_at_end",
                    "status",
                )
            }
            for r in rows
        ],
    )
    if "gate" in c:
        gates = performance_gate(rows, c["gate"])
        atomic(root / "performance_gates.json", gates)
    atomic(root / "inference_benchmark.md", "# Scheduler benchmark\n\n" + table)


if __name__ == "__main__":
    main()
