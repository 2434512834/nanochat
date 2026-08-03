"""Experimental dynamic reasoning-budget and sampling early-stop helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from experiments.reasoning.test_time_compute import (
    candidate_final_answer,
    normalize_consensus_answer,
)

DYNAMIC_REASONING_BUDGET_SCHEMA = "experiments.reasoning.dynamic_reasoning_budget.v1"
CONSENSUS_EARLY_STOP_SCHEMA = "experiments.reasoning.consensus_early_stop.v1"

_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_MATH_KEYWORDS = (
    "solve",
    "prove",
    "calculate",
    "derive",
    "integral",
    "derivative",
    "probability",
    "geometry",
    "equation",
    "function",
    "theorem",
    "证明",
    "求解",
    "计算",
    "推导",
    "积分",
    "导数",
    "概率",
    "几何",
    "方程",
    "函数",
)
_CODE_KEYWORDS = (
    "algorithm",
    "complexity",
    "python",
    "代码",
    "算法",
    "复杂度",
    "debug",
    "implement",
    "class ",
    "def ",
    "import ",
    "```",
)
_MULTISTEP_KEYWORDS = (
    "step by step",
    "explain",
    "analyze",
    "reason",
    "why",
    "compare",
    "逐步",
    "分析",
    "解释",
    "为什么",
    "比较",
    "反例",
)


@dataclass(frozen=True)
class ReasoningBudgetDecision:
    level: str
    budget_tokens: int
    difficulty: float
    reasons: tuple[str, ...]

    def as_dict(self):
        return {
            "schema": DYNAMIC_REASONING_BUDGET_SCHEMA,
            "level": self.level,
            "budget_tokens": self.budget_tokens,
            "difficulty": self.difficulty,
            "reasons": list(self.reasons),
            "router_type": "lexical_heuristic",
            "validation_status": "unvalidated",
            "quality_improvement_claimed": False,
        }


@dataclass(frozen=True)
class ConsensusEarlyStopDecision:
    stop: bool
    reason: str
    samples: int
    best_count: int
    consensus_ratio: float
    best_answer: str

    def as_dict(self):
        return {
            "schema": CONSENSUS_EARLY_STOP_SCHEMA,
            "stop": self.stop,
            "reason": self.reason,
            "samples": self.samples,
            "best_count": self.best_count,
            "consensus_ratio": self.consensus_ratio,
            "best_answer": self.best_answer,
        }


def prompt_text_from_conversation(value):
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        if isinstance(value.get("prompt"), str):
            return value["prompt"]
        messages = value.get("messages")
        if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
            chunks = []
            for message in messages:
                if not isinstance(message, Mapping):
                    continue
                if message.get("role") in {"user", "system", "developer"}:
                    content = message.get("content")
                    if isinstance(content, str) and content.strip():
                        chunks.append(content.strip())
            return "\n".join(chunks)
    raise TypeError("prompt must be text or a conversation mapping")


def _keyword_hits(text, keywords):
    lowered = text.casefold()
    return [keyword for keyword in keywords if keyword.casefold() in lowered]


def estimate_reasoning_difficulty(prompt):
    """Return a lexical routing score, not a calibrated difficulty probability."""
    text = prompt_text_from_conversation(prompt).strip()
    if not text:
        return 0.0, ("empty_prompt",)
    reasons = []
    length_score = min(len(text) / 2000.0, 0.35)
    if length_score >= 0.10:
        reasons.append("long_prompt")
    lines = text.count("\n") + 1
    line_score = min(max(lines - 1, 0) / 20.0, 0.10)
    if line_score:
        reasons.append("multi_line")
    numbers = _NUMBER_RE.findall(text)
    number_score = min(len(numbers) / 12.0, 0.12)
    if len(numbers) >= 3:
        reasons.append("numeric")
    math_hits = _keyword_hits(text, _MATH_KEYWORDS)
    math_score = min(len(math_hits) * 0.08, 0.24)
    if math_hits:
        reasons.append("math")
    code_hits = _keyword_hits(text, _CODE_KEYWORDS)
    code_score = min(len(code_hits) * 0.07, 0.21)
    if code_hits:
        reasons.append("code")
    multistep_hits = _keyword_hits(text, _MULTISTEP_KEYWORDS)
    multistep_score = min(len(multistep_hits) * 0.06, 0.18)
    if multistep_hits:
        reasons.append("multi_step")
    symbol_score = min(
        sum(text.count(symbol) for symbol in ("=", "+", "-", "*", "/", "^")) / 20.0, 0.10
    )
    if symbol_score:
        reasons.append("symbolic")
    difficulty = min(
        1.0,
        length_score
        + line_score
        + number_score
        + math_score
        + code_score
        + multistep_score
        + symbol_score,
    )
    return float(difficulty), tuple(dict.fromkeys(reasons)) or ("plain_prompt",)


def select_reasoning_budget(
    prompt,
    *,
    low_budget=0,
    medium_budget=128,
    high_budget=512,
    low_threshold=0.28,
    high_threshold=0.58,
):
    for name, value in (
        ("low_budget", low_budget),
        ("medium_budget", medium_budget),
        ("high_budget", high_budget),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    for name, value in (
        ("low_threshold", low_threshold),
        ("high_threshold", high_threshold),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be finite")
    low_threshold = float(low_threshold)
    high_threshold = float(high_threshold)
    if not 0.0 <= low_threshold <= high_threshold <= 1.0:
        raise ValueError("thresholds must satisfy 0 <= low_threshold <= high_threshold <= 1")
    difficulty, reasons = estimate_reasoning_difficulty(prompt)
    if difficulty >= high_threshold:
        return ReasoningBudgetDecision("high", int(high_budget), difficulty, reasons)
    if difficulty >= low_threshold:
        return ReasoningBudgetDecision("medium", int(medium_budget), difficulty, reasons)
    return ReasoningBudgetDecision("low", int(low_budget), difficulty, reasons)


def consensus_early_stop(completions, *, threshold=0.75, min_samples=4):
    if isinstance(completions, (str, bytes)) or not isinstance(completions, Sequence):
        raise TypeError("completions must be a sequence of text completions")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
    ):
        raise ValueError("threshold must be finite")
    threshold = float(threshold)
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    if len(completions) < min_samples:
        return ConsensusEarlyStopDecision(
            False, "insufficient_samples", len(completions), 0, 0.0, ""
        )
    normalized = []
    for completion in completions:
        answer = normalize_consensus_answer(candidate_final_answer(completion))
        if answer:
            normalized.append(answer)
    if len(normalized) < min_samples:
        return ConsensusEarlyStopDecision(
            False, "insufficient_valid_samples", len(completions), 0, 0.0, ""
        )
    counts = {answer: normalized.count(answer) for answer in set(normalized)}
    best_answer, best_count = max(counts.items(), key=lambda item: (item[1], item[0]))
    ratio = best_count / len(normalized)
    stop = ratio >= threshold
    return ConsensusEarlyStopDecision(
        stop,
        "consensus_reached" if stop else "consensus_not_reached",
        len(completions),
        best_count,
        float(ratio),
        best_answer,
    )


__all__ = [
    "CONSENSUS_EARLY_STOP_SCHEMA",
    "DYNAMIC_REASONING_BUDGET_SCHEMA",
    "ConsensusEarlyStopDecision",
    "ReasoningBudgetDecision",
    "consensus_early_stop",
    "estimate_reasoning_difficulty",
    "prompt_text_from_conversation",
    "select_reasoning_budget",
]
