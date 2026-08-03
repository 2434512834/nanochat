"""Experimental test-time compute helpers for multi-sample generation.

The model can already sample ``n`` completions. This module turns those samples
into an auditable selection record without mutating checkpoints or requiring a
task-specific verifier.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from nanochat.reasoning import extract_final_answer
from nanochat.verifiers import extract_math_answer

TEST_TIME_SELECTION_SCHEMA = "experiments.reasoning.test_time_selection.v1"

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class CandidateSelection:
    selected_index: int
    mode: str
    scores: tuple[float, ...]
    answers: tuple[str, ...]
    normalized_answers: tuple[str, ...]

    def as_dict(self):
        return {
            "schema": TEST_TIME_SELECTION_SCHEMA,
            "selected_index": self.selected_index,
            "mode": self.mode,
            "scores": list(self.scores),
            "answers": list(self.answers),
            "normalized_answers": list(self.normalized_answers),
        }


def _finite_score(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must contain finite numeric values")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must contain finite numeric values")
    return value


def _score_tuple(values, name, expected):
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a numeric sequence")
    scores = tuple(_finite_score(value, name) for value in values)
    if len(scores) != expected:
        raise ValueError(f"{name} must contain {expected} values")
    return scores


def candidate_final_answer(completion):
    """Extract the answer used for consensus voting.

    Reasoning-tagged outputs prefer the final ``<answer>`` block. Plain math
    completions then use the existing ``ANS=``/boxed-answer extractor.
    """
    if not isinstance(completion, str):
        raise TypeError("completion must be text")
    answer = extract_final_answer(completion)
    math_answer = extract_math_answer(answer)
    return math_answer.strip() if math_answer.strip() else answer.strip()


def normalize_consensus_answer(answer):
    if not isinstance(answer, str):
        raise TypeError("answer must be text")
    answer = answer.strip()
    answer = answer.removeprefix("$").removesuffix("$").strip()
    answer = answer.replace(",", "")
    answer = _WHITESPACE_RE.sub(" ", answer)
    return answer.casefold()


def _length_penalties(completions, length_penalty):
    length_penalty = _finite_score(length_penalty, "length_penalty")
    if length_penalty < 0.0:
        raise ValueError("length_penalty must be non-negative")
    if length_penalty == 0.0:
        return tuple(0.0 for _ in completions)
    max_len = max((len(text) for text in completions), default=1)
    max_len = max(max_len, 1)
    return tuple(length_penalty * (len(text) / max_len) for text in completions)


def select_chat_candidate(
    completions: Sequence[str],
    *,
    mode="majority",
    confidence_scores: Iterable[float] | None = None,
    verifier_scores: Iterable[float] | None = None,
    prm_scores: Iterable[float] | None = None,
    confidence_weight=1.0,
    verifier_weight=1.0,
    prm_weight=1.0,
    length_penalty=0.0,
):
    """Select one completion and return a JSON-safe audit record.

    Modes:
    - ``majority``: pick the earliest candidate with the most common final answer.
    - ``confidence``: pick by caller-provided confidence scores.
    - ``verifier``: pick by caller-provided external verifier scores.
    - ``prm``: pick by process reward model scores.
    - ``hybrid``: sum available consensus/confidence/verifier/PRM scores.
    """
    if isinstance(completions, (str, bytes)) or not isinstance(completions, Sequence):
        raise TypeError("completions must be a non-empty sequence of text completions")
    completions = tuple(completions)
    if not completions:
        raise ValueError("completions must be non-empty")
    for completion in completions:
        if not isinstance(completion, str):
            raise TypeError("every completion must be text")
    if mode not in {"majority", "confidence", "verifier", "prm", "hybrid"}:
        raise ValueError("mode must be one of: majority, confidence, verifier, prm, hybrid")

    answers = tuple(candidate_final_answer(completion) for completion in completions)
    normalized = tuple(normalize_consensus_answer(answer) for answer in answers)
    counts = {answer: normalized.count(answer) for answer in set(normalized)}
    consensus_scores = tuple(float(counts[answer]) for answer in normalized)
    penalties = _length_penalties(completions, length_penalty)

    confidence = _score_tuple(confidence_scores, "confidence_scores", len(completions))
    verifier = _score_tuple(verifier_scores, "verifier_scores", len(completions))
    prm = _score_tuple(prm_scores, "prm_scores", len(completions))

    if mode == "majority":
        scores = consensus_scores
    elif mode == "confidence":
        if confidence is None:
            raise ValueError("confidence mode requires confidence_scores")
        scores = confidence
    elif mode == "verifier":
        if verifier is None:
            raise ValueError("verifier mode requires verifier_scores")
        scores = verifier
    elif mode == "prm":
        if prm is None:
            raise ValueError("prm mode requires prm_scores")
        scores = prm
    else:
        weighted = [consensus_scores[index] for index in range(len(completions))]
        if confidence is not None:
            weight = _finite_score(confidence_weight, "confidence_weight")
            weighted = [score + weight * confidence[index] for index, score in enumerate(weighted)]
        if verifier is not None:
            weight = _finite_score(verifier_weight, "verifier_weight")
            weighted = [score + weight * verifier[index] for index, score in enumerate(weighted)]
        if prm is not None:
            weight = _finite_score(prm_weight, "prm_weight")
            weighted = [score + weight * prm[index] for index, score in enumerate(weighted)]
        scores = tuple(weighted)

    adjusted = tuple(score - penalty for score, penalty in zip(scores, penalties, strict=False))
    selected = max(range(len(adjusted)), key=lambda index: (adjusted[index], -index))
    return CandidateSelection(
        selected_index=selected,
        mode=mode,
        scores=tuple(float(score) for score in adjusted),
        answers=answers,
        normalized_answers=normalized,
    )


__all__ = [
    "CandidateSelection",
    "TEST_TIME_SELECTION_SCHEMA",
    "candidate_final_answer",
    "normalize_consensus_answer",
    "select_chat_candidate",
]
