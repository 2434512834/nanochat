"""Deterministic, model-independent Qwen evaluation fixtures and diagnostics."""
import json
import math
import random
import re
from pathlib import Path


def prompts():
    """Keep the order fixed: batch composition can change generation."""
    rng = random.Random(582901)
    for _ in range(24):
        a, b, c = rng.sample(range(101, 999), 3)
        u, v, w = rng.sample("海棠 栀子 牡丹 山茶 兰花 茉莉 樱花 水仙 芍药 月季".split(), 3)
        code = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=8))
        yield "sum", f"只写结果的阿拉伯数字。{a}+{b}等于多少？", str(a+b)
        yield "copy", f"请逐字复制括号内的编号，只输出编号：（{code}）", code
        yield "change", f"储物格{a}原先放了{u}，{b}放了{v}。现在把{a}里的物品换成{w}。{a}里现在是什么？只写花名。", w
        yield "extract", f"三班的代号分别是：红班{c}，蓝班{b}，绿班{a}。蓝班的代号是什么？仅输出数字。", str(b)


def score_answers(answers):
    rows = []
    counts = {}
    last_number = 0
    for (kind, prompt, expected), answer in zip(prompts(), answers, strict=True):
        correct = answer.strip().removesuffix("。") == expected
        counts[kind] = counts.get(kind, 0) + int(correct)
        if kind == "sum":
            last_number += re.findall("[0-9]+", answer)[-1:] == [expected]
        rows.append(dict(kind=kind, prompt=prompt, expected=expected, answer=answer, correct=correct))
    return dict(total=len(rows), correct=sum(counts.values()), by_kind=counts,
                sum_last_number=last_number, rows=rows)


def guarded_kd_rate(row, averages, lr, warmup, *, same_source=False):
    """Use the same reduced metrics on all ranks before committing an update."""
    if not all(math.isfinite(row[k]) for k in ("loss", "norm", "kl", "ce")):
        raise FloatingPointError(f"Non-finite KD metrics at step {row['step']}")
    for key, floor in (("loss", .01), ("norm", 1.)):
        if key in averages and row[key] > 10 * max(floor, averages[key]):
            raise FloatingPointError(f"KD {key} spike at step {row['step']}")
    if same_source:
        lr = min(lr, 1e-6)
    else:
        lr = min(lr, 1e-6 * max(1., row["kl"] / .01))
    return lr * min(1., row["step"] / max(1, warmup))


def memory_growth(samples, tolerance=8 << 20):
    """Flag retained allocations and allocator fragmentation separately."""
    if len(samples) < 2:
        raise ValueError("Need at least two memory samples")
    return {key: samples[-1][key] - samples[0][key]
            for key in ("allocated", "inactive_split", "reserved")
            if samples[-1][key] - samples[0][key] > tolerance}


def training_metrics(path, steps):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len(rows) != steps or not rows:
        raise ValueError(f"Expected {steps} training steps, got {len(rows)}")
    mean_norm = rows[0]["norm"]
    for i, row in enumerate(rows, 1):
        if row["step"] != i or row["norm"] <= 0 or not all(math.isfinite(row[k]) for k in ("loss", "norm")):
            raise ValueError(f"Invalid metrics at step {i}")
        if i > 10 and row["norm"] > 10 * max(1., mean_norm):
            raise ValueError(f"Gradient spike at step {i}")
        mean_norm = .95 * mean_norm + .05 * row["norm"]
    return rows


def compare_runs(run, baseline):
    changes = [i for i, (a, b) in enumerate(zip(run, baseline, strict=True), 1) if a != b]
    return dict(first_difference=changes[0] if changes else None, changed_steps=len(changes))


def rollout_metrics(rows, steps):
    if len(rows) != steps or not rows:
        raise ValueError("Incomplete GRPO run")
    previous = -1
    for i, row in enumerate(rows, 1):
        attempt = row["attempt"]
        rewards = row["rewards"]
        if (row["step"] != i or attempt <= previous or len(set(rewards)) < 2
                or len(rewards) != len(row["samples"]) or not all(map(math.isfinite, rewards))
                or not math.isfinite(row["loss"]) or not math.isfinite(row["norm"])
                or row["skipped_groups"] != attempt + 1 - i
                or not math.isclose(row["skip_rate"], (attempt + 1 - i) / (attempt + 1))):
            raise ValueError(f"Invalid GRPO update {i}")
        previous = attempt
    return dict(steps=steps, groups=previous + 1, skipped=previous + 1 - steps,
                skip_rate=rows[-1]["skip_rate"])
