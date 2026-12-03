"""Window-level text compaction and relevance packing utilities.

These helpers improve the amount of useful information that fits inside a
fixed token window before the model sees it. They are deterministic and do not
claim semantic summarization: callers can use them before tokenization or as a
candidate selection stage before model-side compressed attention.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable

_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_WORD_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)
_LONG_HEX_RE = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_LONG_NUMBER_RE = re.compile(r"\b\d{7,}\b")


@dataclass(frozen=True)
class PackedSegment:
    text: str
    score: float
    token_count: int
    source_index: int
    reason: str


@dataclass(frozen=True)
class PackedWindow:
    text: str
    segments: tuple[PackedSegment, ...]
    token_budget: int
    used_tokens: int
    dropped_segments: int


def compact_text_for_window(text: str) -> str:
    """Reduce low-value formatting noise without changing semantic order."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _LONG_HEX_RE.sub("<hex-id>", text)
    text = _LONG_NUMBER_RE.sub("<long-number>", text)
    lines = []
    previous = None
    for raw_line in text.split("\n"):
        line = _WHITESPACE_RE.sub(" ", raw_line).strip()
        if not line:
            lines.append("")
            previous = None
            continue
        if line == previous:
            continue
        lines.append(line)
        previous = line
    return _BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).strip()


def _terms(text: str) -> Counter[str]:
    return Counter(term.lower() for term in _WORD_RE.findall(text))


def relevance_score(query: str, text: str) -> float:
    """Cheap lexical relevance score for deterministic window packing."""
    query_terms = _terms(query)
    text_terms = _terms(text)
    if not query_terms or not text_terms:
        return 0.0
    score = 0.0
    total_text_terms = sum(text_terms.values())
    for term, q_count in query_terms.items():
        t_count = text_terms.get(term, 0)
        if t_count:
            score += (1.0 + math.log1p(t_count)) * (1.0 + math.log1p(q_count))
    return score / math.sqrt(max(total_text_terms, 1))


def _count_tokens(text: str, token_counter: Callable[[str], int] | None) -> int:
    if token_counter is None:
        return max(1, len(text) // 4)
    count = token_counter(text)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("token_counter must return a non-negative integer")
    return count


def pack_relevant_window(
    *,
    query: str,
    segments: Iterable[str],
    token_budget: int,
    token_counter: Callable[[str], int] | None = None,
    reserve_recent: int = 2,
    separator: str = "\n\n",
) -> PackedWindow:
    """Pack compacted segments into a fixed token budget by recency and relevance."""
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0:
        raise ValueError("token_budget must be a positive integer")
    if isinstance(reserve_recent, bool) or not isinstance(reserve_recent, int) or reserve_recent < 0:
        raise ValueError("reserve_recent must be a non-negative integer")

    compacted = [compact_text_for_window(segment) for segment in segments]
    compacted = [segment for segment in compacted if segment]
    recent_start = max(0, len(compacted) - reserve_recent)
    candidates = []
    for index, text in enumerate(compacted):
        score = relevance_score(query, text)
        reason = "recent" if index >= recent_start else "relevance"
        if reason == "recent":
            score += 1_000_000.0 + index
        candidates.append(
            PackedSegment(
                text=text,
                score=score,
                token_count=_count_tokens(text, token_counter),
                source_index=index,
                reason=reason,
            )
        )

    ordered = sorted(candidates, key=lambda item: (-item.score, item.source_index))
    selected = []
    used_tokens = 0
    separator_tokens = _count_tokens(separator, token_counter) if ordered else 0
    for candidate in ordered:
        extra = candidate.token_count + (separator_tokens if selected else 0)
        if used_tokens + extra > token_budget:
            continue
        selected.append(candidate)
        used_tokens += extra

    selected = sorted(selected, key=lambda item: item.source_index)
    return PackedWindow(
        text=separator.join(item.text for item in selected),
        segments=tuple(selected),
        token_budget=token_budget,
        used_tokens=used_tokens,
        dropped_segments=len(candidates) - len(selected),
    )
