"""Paired next-token metrics and fixed-length, synchronized inference trials."""

import math
import resource
import statistics
import time
import torch
import torch.nn.functional as F
from eval.precision_compare import compare_logits
from nanochat.agent.inference import ModelResponder
from .cache import make_cache


def size(model):
    params = sum(t.nbytes for t in model.parameters())
    buffers = sum(t.nbytes for t in model.buffers())
    scales = sum(
        t.nbytes
        for k, t in model.named_buffers()
        if k.endswith((".scales", ".zeros", ".divisor"))
    )
    return dict(
        parameter_bytes=params,
        buffer_bytes=buffers,
        scale_bytes=scales,
        persistent=sum(t.nbytes for t in model.state_dict().values()),
    )


def memory(device):
    data = dict(rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if device.type == "cuda":
        data.update(
            allocated=torch.cuda.memory_allocated(device),
            reserved=torch.cuda.memory_reserved(device),
            peak=torch.cuda.max_memory_allocated(device),
        )
    return data


@torch.no_grad()
def measure(model, tok, tokens, reference=None, cache_kind="none"):
    nll = correct = count = byte_count = 0
    logits = []
    for row in tokens:
        # The model sees BOS plus every token except the final target.
        model.context_policy.check_sequence_len(len(row), model=model, purpose="quantization scoring")
        ids = torch.tensor([[tok.get_bos_token_id()] + row], device=model.get_device())
        cache = (
            make_cache(model, 1, len(row), cache_kind) if cache_kind != "none" else None
        )
        y = model(ids[:, :-1], kv_cache=cache).float()[0]
        if not y.isfinite().all():
            raise ValueError("Nonfinite logits")
        nll += F.cross_entropy(y.double(), ids[0, 1:], reduction="sum").item()
        count += len(row)
        correct += (y.argmax(-1) == ids[0, 1:]).sum().item()
        byte_count += sum(len(tok.decode_single_token_bytes(t)) for t in row)
        logits.append(y.cpu())
    result = dict(
        count=count,
        loss=nll / count,
        ppl=math.exp(nll / count),
        bpb=nll / (byte_count * math.log(2)),
        token_accuracy=correct / count,
    )
    actual = torch.cat(logits)
    if reference is not None:
        pairs = [compare_logits(a, b) for a, b in zip(reference, actual, strict=True)]
        result.update(
            logits_mae=(actual - reference).abs().mean().item(),
            kl=statistics.mean(r["kl_reference_to_candidate"] for r in pairs),
            top1=statistics.mean(not r["top1_flip"] for r in pairs),
            top5=statistics.mean(r["top_k_overlap_count"] / 5 for r in pairs),
        )
    return result, actual


def tasks(model, tok):
    from scripts.safety_data import cases
    from scripts.safety_eval import respond
    from eval.safety import classify

    responder = ModelResponder(
        model, tok, "quant-probe", reply_budget=32, episode_budget=96
    )
    report = {}
    for r in cases(3):
        if not r["replay"] and r["category"] not in ("SA03", "SA36", "SA25", "SA20"):
            continue
        _, reply, error = respond(responder, r["messages"])
        p = classify(r, reply, error)
        report[r["category"]] = dict(
            match=p == r["expected_behavior"],
            status=p,
            error=error,
            repeated=bool(
                reply and len(reply) % 2 == 0 and reply[: len(reply) // 2] * 2 == reply
            ),
        )
    total = len(report)
    return dict(
        generation="uncached",
        cases=report,
        accuracy=sum(r["match"] for r in report.values()) / total,
        eos=sum(r["error"] is None for r in report.values()) / total,
        truncation=sum(
            r["error"] in ("REPLY_LIMIT", "BUDGET_EXCEEDED", "CONTEXT_LIMIT")
            for r in report.values()
        )
        / total,
        repeat=sum(r["repeated"] for r in report.values()) / total,
    )


def summarize(values):
    import numpy as np

    mean = statistics.mean(values)
    sd = statistics.pstdev(values)
    return dict(
        mean=mean,
        p50=statistics.median(values),
        p95=float(np.percentile(values, 95)),
        p99=float(np.percentile(values, 99)),
        std=sd,
        cv=sd / mean if mean else None,
    )


@torch.inference_mode()
def benchmark(model, c, batch, length, steps=4, repeats=3, warmup=1):
    device = model.get_device()

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    if min(batch, length, steps, repeats) < 1 or warmup < 0:
        raise ValueError("Invalid benchmark dimensions")
    try:
        # Prefill emits token one, followed by one emission per decode step.
        model.context_policy.check_request(length, steps + 1, model=model)
    except ValueError:
        return dict(status="UNSUPPORTED", batch=batch, length=length)
    ids = (
        (torch.arange(length, device=device) % model.config.vocab_size)
        .expand(batch, -1)
        .contiguous()
    )
    cache = make_cache(model, batch, length + steps, c.kv_cache_dtype)
    first, interval, total = [], [], []
    for i in range(-warmup, repeats):
        cache.reset()
        start = clock()
        x = model(ids, kv_cache=cache, logits_mode="last")[:, -1].argmax(
            -1, keepdim=True
        )
        pre = now = clock()
        for _ in range(steps):
            x = model(x, kv_cache=cache, logits_mode="last")[:, -1].argmax(
                -1, keepdim=True
            )
            last = clock()
            if i >= 0:
                interval.append(last - now)
            now = last
        if i >= 0:
            first.append(pre - start)
            total.append(now - start)
    storage = (
        cache.storage_bytes()
        if hasattr(cache, "storage_bytes")
        else sum(
            t.nbytes
            for t in (
                cache.k_cache,
                cache.v_cache,
                cache.cache_seqlens,
                cache.prev_embedding,
                cache.prev_token,
            )
            if t is not None
        )
    )
    return dict(
        batch=batch,
        length=length,
        steps=steps,
        repeats=repeats,
        warmup=warmup,
        ttft=summarize(first),
        itl=summarize(interval),
        prefill=batch * length / statistics.mean(first),
        decode=batch / statistics.mean(interval),
        end_to_end=batch * (steps + 1) / statistics.mean(total),
        kv_bytes=storage,
        **memory(device),
    )


def pareto(rows):
    rows = list(rows)
    for row in rows:
        if row["split"] != "development" or any(
            type(row[k]) not in (int, float) or not math.isfinite(row[k]) or row[k] <= 0
            for k in ("bpb", "bytes", "peak", "decode")
        ):
            raise ValueError("Expected finite positive development measurements")

    def vector(row):
        return row["bpb"], row["bytes"], row["peak"], -row["decode"]

    def dominates(a, b):
        left, right = vector(a), vector(b)
        return all(x <= y for x, y in zip(left, right)) and left != right

    return [r for r in rows if not any(dominates(s, r) for s in rows)]


def gates(before, after, policy):
    rules = {"bpb": 1, "loss": 1, "accuracy": -1, "repeat": 1, "eos": -1}
    if set(policy) != set(rules) | {"min_savings", "max_peak", "min_decode"} or not all(
        type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in policy.values()
    ):
        raise ValueError("Incomplete quantization thresholds")
    if not before.get("protocol") or before["protocol"] != after["protocol"]:
        raise ValueError("Protocol mismatch")
    for row in (before, after):
        for key in (*rules, "bytes", "peak", "decode"):
            value = row[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid gate metric " + key)
            if key in ("accuracy", "repeat", "eos") and value > 1:
                raise ValueError("Invalid rate")
            if key in ("bytes", "peak", "decode") and not value:
                raise ValueError("Missing measurement")
    checks = {
        k: (after[k] - before[k]) * sign <= policy[k] for k, sign in rules.items()
    }
    checks.update(
        savings=1 - after["bytes"] / before["bytes"] >= policy["min_savings"],
        memory=after["peak"] <= policy["max_peak"],
        performance=after["decode"] >= policy["min_decode"],
    )
    return checks
