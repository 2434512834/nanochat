"""Small, deterministic retrieval probes within a checkpoint's context limit.

The probe measures retrieval of a single record amid same-shaped distractors.
Its result is a diagnostic for the tested lengths, not a general long-document
comprehension claim or a replacement for a broader RULER evaluation.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from typing import Callable

from eval.fixed_scoring import SCORING_RULES_VERSION, score_case


PROBE_VERSION = 1
KINDS = ("key", "name", "number", "copy")
POSITIONS = ("head", "middle", "tail")
_MAX_FILLER = 4096


def _record_for(kind: str, seed: int) -> tuple[str, str, str, str]:
    rng = random.Random(seed)
    key = f"K{rng.randrange(1_000_000):06d}"
    if kind == "key":
        answer, field, rule = f"T{rng.randrange(100_000_000):08d}", "代码", "literal_v2"
    elif kind == "name":
        answer, field, rule = rng.choice(("林子衡", "周嘉宁", "陈思远", "王若溪")), "姓名", "zh_short_v2"
    elif kind == "number":
        answer, field, rule = str(rng.randrange(10_000_000, 99_999_999)), "数字", "decimal_literal_v2"
    elif kind == "copy":
        answer, field, rule = f"Ab {rng.randrange(100):02d}-Z{rng.randrange(10)}", "原样字符串", "literal_v2"
    else:
        raise ValueError(f"unknown probe kind: {kind!r}")
    return key, answer, field, rule


def _filler(seed: int, index: int, kind: str) -> str:
    code = (seed * 65537 + index * 7919) % 1_000_000
    if kind == "key":
        field, value = "代码", f"F{index:05d}X"
    elif kind == "name":
        field, value = "姓名", f"旁例{index:05d}"
    elif kind == "number":
        field, value = "数字", f"{code:08d}"
    else:
        field, value = "原样字符串", f"Bb {index % 100:02d}-Y{index % 10}"
    return f"干扰记录 D{index:05d}：{field}={value}。\n"


def _render(seed: int, kind: str, position: str, filler_count: int):
    if kind == "join":
        rng = random.Random(seed)
        project, other = rng.sample(range(10, 99), 2)
        rule, decoy = rng.sample(range(10, 99), 2)
        amount, wrong = rng.sample(range(10, 99), 2)
        first, second, noise, noise_value = rng.sample(range(10, 99), 4)
        link = f"[{first}] P{project}=R{rule}\n"
        value = f"[{second}] R{rule}={amount}\n"
        distractor = f"[{noise}] P{other}=R{decoy}\n"
        filler = [f"P{100+i}=R{100+i},{100+i+i%7}\n" for i in range(filler_count)]
        entries = [distractor, *filler, f"[{noise_value}] R{decoy}={wrong}\n"]
        index = {"head": 0, "middle": len(entries)//2, "tail": len(entries)}[position]
        entries.insert(index, link)
        entries.insert(rng.choice((0, 1)) if position == "tail" else len(entries) - rng.randrange(2), value)
        prompt = "".join(entries) + f"P{project}的值？输出 值/项目行号/规则行号"
        return prompt, prompt.index(link), f"{amount}/{first}/{second}", "literal_v2"
    key, answer, field, rule = _record_for(kind, seed)
    if position == "head":
        before_count = 0
    elif position == "middle":
        before_count = filler_count // 2
    elif position == "tail":
        before_count = filler_count
    else:
        raise ValueError(f"unknown probe position: {position!r}")
    header = "以下记录彼此独立。按编号查找，只输出所问字段的值，不要解释。\n"
    before = "".join(_filler(seed, index, kind) for index in range(before_count))
    after = "".join(_filler(seed, index, kind) for index in range(before_count, filler_count))
    needle = f"目标记录 {key}：{field}={answer}。\n"
    query = f"问题：目标记录 {key} 的{field}是什么？只输出值。\n答案："
    prompt = header + before + needle + after + query
    return prompt, len(header) + len(before), answer, rule


def build_probe(*, kind: str, position: str, target_input_tokens: int,
                seed: int, context_limit: int, max_new_tokens: int,
                encode_prompt: Callable[[str], list[int]]) -> tuple[dict, list[int]]:
    """Fit distractors without truncating; return probe metadata and real IDs."""
    if kind not in (*KINDS, "join") or position not in POSITIONS:
        raise ValueError("unknown probe kind or position")
    if any(type(value) is not int or value <= 0 for value in
           (target_input_tokens, context_limit, max_new_tokens)):
        raise ValueError("target length, context limit, and max_new_tokens must be positive integers")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")

    def candidate(count):
        prompt, offset, answer, rule = _render(seed, kind, position, count)
        tokens = list(encode_prompt(prompt))
        if not tokens:
            raise ValueError("prompt renderer produced no tokens")
        return prompt, offset, answer, rule, tokens

    minimum = candidate(0)
    limit = min(target_input_tokens, context_limit - max_new_tokens)
    if limit < len(minimum[4]):
        prompt, offset, answer, rule, tokens = minimum
        status, reason, count = "unsupported", "minimum prompt exceeds requested or available length", 0
    else:
        lower, upper = 0, 1
        while upper < _MAX_FILLER and len(candidate(upper)[4]) <= limit:
            lower, upper = upper, min(upper * 2, _MAX_FILLER)
        if upper == _MAX_FILLER and len(candidate(upper)[4]) <= limit:
            lower = upper
        else:
            while lower + 1 < upper:
                midpoint = (lower + upper) // 2
                if len(candidate(midpoint)[4]) <= limit:
                    lower = midpoint
                else:
                    upper = midpoint
        count = lower
        prompt, offset, answer, rule, tokens = candidate(count)
        status, reason = "ready", None
        if target_input_tokens > context_limit - max_new_tokens:
            status, reason = "unsupported", "requested input plus output exceeds checkpoint context limit"
        elif target_input_tokens - len(tokens) > max(96, target_input_tokens // 20):
            status, reason = "unsupported", "filler cap or granularity cannot reach requested input length"
    probe = {
        "probe_version": PROBE_VERSION, "kind": kind, "position": position,
        "seed": seed, "target_input_tokens": target_input_tokens,
        "actual_input_tokens": len(tokens), "context_limit": context_limit,
        "max_new_tokens": max_new_tokens, "distractor_count": count,
        "needle_char_offset": offset, "truncated": False,
        "prompt": prompt, "answer": answer, "metric": "exact",
        "scoring_rule": rule, "status": status, "reason": reason,
        "prompt_tokens_sha256": hashlib.sha256(
            json.dumps([int(token) for token in tokens], separators=(",", ":")).encode("ascii")
        ).hexdigest(),
    }
    return probe, tokens


def probe_suite_sha256(probes: list[dict]) -> str:
    payload = json.dumps(probes, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def summarize_probes(rows: list[dict], *, accuracy_threshold: float = 0.8,
                     min_cases_per_position: int = 8) -> dict:
    """Summarize tested lengths; mark the largest passing probe length only."""
    if not 0 <= accuracy_threshold <= 1 or min_cases_per_position < 1:
        raise ValueError("invalid probe acceptance threshold or minimum case count")
    by_length = defaultdict(lambda: {"scored": [], "unsupported": []})
    for row in rows:
        target = row["target_input_tokens"]
        if row["status"] == "scored":
            by_length[target]["scored"].append(row)
        elif row["status"] == "unsupported":
            by_length[target]["unsupported"].append(row)
        else:
            raise ValueError(f"unexpected probe status: {row['status']!r}")

    lengths = {}
    largest_passing = None
    largest_passing_actual = None
    for target, groups in sorted(by_length.items()):
        scored = groups["scored"]
        positions = {}
        for position in POSITIONS:
            subset = [row for row in scored if row["position"] == position]
            correct = sum(bool(row["normalized_correct"]) for row in subset)
            positions[position] = {"correct": correct, "total": len(subset),
                                   "accuracy": correct / len(subset) if subset else None}
        strict_correct = sum(bool(row["strict_correct"]) for row in scored)
        normalized_correct = sum(bool(row["normalized_correct"]) for row in scored)
        passing = not groups["unsupported"] and all(
            result["total"] >= min_cases_per_position
            and result["accuracy"] >= accuracy_threshold
            for result in positions.values()
        )
        if passing:
            largest_passing = target
            largest_passing_actual = min(row["actual_input_tokens"] for row in scored)
        lengths[target] = {
            "scored": len(scored), "unsupported": len(groups["unsupported"]),
            "actual_input_min": min((row["actual_input_tokens"] for row in scored), default=None),
            "actual_input_max": max((row["actual_input_tokens"] for row in scored), default=None),
            "strict_correct": strict_correct, "normalized_correct": normalized_correct,
            "strict_accuracy": strict_correct / len(scored) if scored else None,
            "normalized_accuracy": normalized_correct / len(scored) if scored else None,
            "by_position": positions, "passes_probe_threshold": passing,
        }
        join = [row for row in scored if "answer_correct" in row]
        if join:
            lengths[target]["answer_accuracy"] = sum(r["answer_correct"] for r in join) / len(join)
            lengths[target]["evidence_accuracy"] = sum(r["evidence_correct"] for r in join) / len(join)
    return {"probe_version": PROBE_VERSION,
            "scoring_rules_version": SCORING_RULES_VERSION,
            "accuracy_threshold": accuracy_threshold,
            "min_cases_per_position": min_cases_per_position,
            "largest_passing_target_input_tokens": largest_passing,
            "largest_passing_actual_input_tokens": largest_passing_actual,
            "by_target_length": lengths}


def score_probe(probe: dict, completion: str) -> dict:
    if probe["status"] != "ready":
        raise ValueError("only ready probes can be scored")
    scores = score_case(probe, completion)
    if probe["kind"] == "join":
        actual = completion.strip().split("/")
        expected = probe["answer"].split("/")
        scores["answer_correct"] = actual[0].strip() == expected[0]
        scores["evidence_correct"] = [s.strip() for s in actual[1:]] == expected[1:]
    return {**probe, "completion": completion, **scores, "status": "scored"}
