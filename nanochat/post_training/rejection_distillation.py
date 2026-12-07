"""Build SFT rows from rejection-sampling rollouts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from math import isfinite

from nanochat.fingerprints import canonical_json_sha256
from nanochat.report_artifacts import records_to_jsonl
from tasks.verifiers import DEFAULT_VERIFIER_REGISTRY, STRICT_TEXT_VERIFIERS

REJECTION_DISTILLATION_SCHEMA = "nanochat.rejection_sampling_distillation.v1"
REJECTION_DISTILLATION_REPORT_SCHEMA = "nanochat.rejection_sampling_distillation_report.v1"


_TEXT_KEYS = ("text", "completion", "response", "answer", "content", "output")
_PROMPT_KEYS = ("prompt", "question", "query", "instruction", "input", "problem")


class _Selection:
    def __init__(self, selected_index, selector, scores):
        self.selected_index = selected_index
        self.selector = selector
        self.scores = tuple(scores)

    def as_dict(self):
        return {
            "selected_index": self.selected_index,
            "selector": self.selector,
            "scores": list(self.scores),
        }


def _as_float(value, *, default=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        value = float(value)
    except OverflowError:
        return default
    return value if isfinite(value) else default


def _first_text(record, keys):
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _candidate_text(candidate, *, preserve=False):
    if isinstance(candidate, str):
        text = candidate if preserve else candidate.strip()
    elif isinstance(candidate, Mapping):
        text = next(
            (candidate[key] for key in _TEXT_KEYS if isinstance(candidate.get(key), str)),
            "",
        ) if preserve else _first_text(candidate, _TEXT_KEYS)
    else:
        raise ValueError("candidate must be text or an object")
    if not text:
        raise ValueError("candidate text is empty")
    return text


def _conversation_messages(row):
    messages = row.get("messages")
    if messages is None and isinstance(row.get("conversation"), Mapping):
        messages = row["conversation"].get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        normalized = []
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise ValueError(f"messages[{index}] must be an object")
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                raise ValueError(f"messages[{index}] must contain text role/content")
            normalized_message = {"role": role, "content": content}
            if "reasoning_content" in message:
                reasoning = message["reasoning_content"]
                if role != "assistant" or (reasoning is not None and not isinstance(reasoning, str)):
                    raise ValueError(f"messages[{index}] has invalid reasoning_content")
                normalized_message["reasoning_content"] = reasoning
            normalized.append(normalized_message)
        while (
            normalized
            and normalized[-1]["role"] == "assistant"
            and not normalized[-1]["content"].strip()
        ):
            normalized.pop()
        if normalized and normalized[-1]["role"] == "assistant":
            normalized = normalized[:-1]
        if normalized:
            return normalized
    prompt = _first_text(row, _PROMPT_KEYS)
    if prompt:
        return [{"role": "user", "content": prompt}]
    raise ValueError("row must contain messages/conversation.messages or a prompt field")


def _candidate_scores(candidates, keys):
    values = []
    found = False
    for candidate in candidates:
        if isinstance(candidate, Mapping):
            for key in keys:
                value = _as_float(candidate.get(key))
                if value is not None:
                    values.append(value)
                    found = True
                    break
            else:
                values.append(0.0)
        else:
            values.append(0.0)
    return values if found else None


def _candidate_verifier_score(candidate, *, allow_generic_score=False):
    if not isinstance(candidate, Mapping):
        return None
    verification = candidate.get("verification")
    if candidate.get("correct") is False or (
        isinstance(verification, Mapping) and verification.get("correct") is False
    ):
        return -1.0
    for key in ("verifier_score", "verification_score"):
        value = _as_float(candidate.get(key))
        if value is not None:
            return value
    if isinstance(verification, Mapping):
        value = _as_float(verification.get("score"))
        if value is not None:
            return value
        if verification.get("correct") is True:
            return 1.0
    if candidate.get("correct") is True:
        return 1.0
    return _as_float(candidate.get("score")) if allow_generic_score else None


def _validate_selection_options(length_penalty, verifier_threshold):
    penalty = _as_float(length_penalty)
    threshold = _as_float(verifier_threshold)
    if penalty is None or penalty < 0:
        raise ValueError("length penalty must be finite and non-negative")
    if threshold is None or not 0 <= threshold <= 1:
        raise ValueError("verifier threshold must be between zero and one")


def _select_candidate(candidates, *, selector, length_penalty, verifier_threshold, preserve=False):
    completions = tuple(_candidate_text(candidate, preserve=preserve) for candidate in candidates)
    verifier_scores = [
        _candidate_verifier_score(candidate, allow_generic_score=verifier_threshold is None)
        for candidate in candidates
    ]
    eligible = [
        index for index, score in enumerate(verifier_scores)
        if verifier_threshold is None or (score is not None and score >= verifier_threshold)
    ]
    if not eligible:
        raise ValueError("no candidate passes verifier threshold")
    prm_scores = _candidate_scores(candidates, ("prm_score", "process_score", "process_reward"))
    confidence_scores = _candidate_scores(
        candidates, ("confidence_score", "confidence", "rm_score", "reward")
    )
    if selector == "majority":
        votes = Counter(completions[index] for index in eligible)
        base_scores = [votes[text] for text in completions]
    elif selector in {"verifier", "hybrid"} and any(score is not None for score in verifier_scores):
        base_scores = [score if score is not None else 0.0 for score in verifier_scores]
    elif selector in {"prm", "hybrid"} and prm_scores is not None:
        base_scores = prm_scores
    elif selector in {"confidence", "hybrid"} and confidence_scores is not None:
        base_scores = confidence_scores
    else:
        base_scores = [0.0 for _candidate in candidates]
    scores = [
        float(score) - float(length_penalty) * len(text)
        for score, text in zip(base_scores, completions, strict=True)
    ]
    if any(not isfinite(score) for score in scores):
        raise ValueError("candidate ranking overflowed")
    selected_index = max(eligible, key=lambda index: (scores[index], -index))
    return _Selection(selected_index, selector, scores), completions, eligible


def build_distilled_sft_record(
    row,
    *,
    source_line=None,
    selector="hybrid",
    length_penalty=0.0,
    require_verifier=False,
    verifier_threshold=1.0,
    verify_candidates=False,
):
    """Convert one rollout row into a selected SFT row.

    The accepted row keeps lineage for audit/replay and never hides which
    candidate was selected.
    """
    if not isinstance(row, Mapping):
        raise ValueError("row must be an object")
    candidates = row.get("candidates") or row.get("samples") or row.get("completions")
    if (
        isinstance(candidates, (str, bytes))
        or not isinstance(candidates, Sequence)
        or not candidates
    ):
        raise ValueError("row must contain a non-empty candidates/samples/completions list")
    if selector not in {"majority", "confidence", "verifier", "prm", "hybrid"}:
        raise ValueError("unsupported selector")
    _validate_selection_options(length_penalty, verifier_threshold)
    prompt_messages = _conversation_messages(row)
    verification_results = None
    preserve = False
    if verify_candidates:
        binding = DEFAULT_VERIFIER_REGISTRY.build(row.get("verifier"), online_safe_only=True)
        if binding is None:
            raise ValueError("candidate verification requires a row verifier")
        preserve = binding.name in STRICT_TEXT_VERIFIERS
        problem = next((message["content"] for message in reversed(prompt_messages)
                        if message["role"] == "user"), None)
        if problem is None:
            raise ValueError("candidate verification requires a user message")
        verification_results = [binding.verify(problem, _candidate_text(candidate, preserve=preserve))
                                for candidate in candidates]
        candidates = [
            {
                **({key: value for key, value in candidate.items() if key != "verification"}
                   if isinstance(candidate, Mapping) else {"text": candidate}),
                "verifier_score": result.score,
                "correct": result.correct,
            }
            for candidate, result in zip(candidates, verification_results, strict=True)
        ]
    selection, completions, eligible = _select_candidate(
        candidates,
        selector=selector,
        length_penalty=length_penalty,
        verifier_threshold=verifier_threshold if require_verifier else None,
        preserve=preserve,
    )
    selected_candidate = candidates[selection.selected_index]
    verifier_score = _candidate_verifier_score(selected_candidate)
    selected_text = completions[selection.selected_index]
    record_id = _first_text(row, ("id", "uid", "source_id")) or (
        f"line-{source_line}" if source_line is not None else canonical_json_sha256(row)
    )
    lineage = {
        "schema": REJECTION_DISTILLATION_SCHEMA,
        "source_id": record_id,
        "source_line": source_line,
        "selector": selector,
        "selected_index": selection.selected_index,
        "selection": selection.as_dict(),
        "num_candidates": len(candidates),
        "num_eligible_candidates": len(eligible),
        "selected_verifier_score": verifier_score,
        "supervision": (
            "verified" if verifier_score is not None and verifier_score >= verifier_threshold
            else "weak"
        ),
    }
    if verification_results is not None:
        result = verification_results[selection.selected_index]
        lineage["executed_verifier"] = result.verifier
        lineage["verifier_correct"] = result.correct
    return {
        "messages": prompt_messages + [{"role": "assistant", "content": selected_text}],
        "sft_options": {
            "source": "rejection_sampling_distillation",
            "truncation": "error",
        },
        "metadata": {
            "id": record_id,
            "distillation": lineage,
        },
    }


def build_distilled_sft_dataset(
    rows,
    *,
    selector="hybrid",
    length_penalty=0.0,
    require_verifier=False,
    verifier_threshold=1.0,
    dedupe=True,
    generation_source=None,
    verify_candidates=False,
):
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of mappings")
    _validate_selection_options(length_penalty, verifier_threshold)
    records = []
    dropped = []
    seen = set()
    for index, row in enumerate(rows):
        try:
            record = build_distilled_sft_record(
                row,
                source_line=index + 1,
                selector=selector,
                length_penalty=length_penalty,
                require_verifier=require_verifier,
                verifier_threshold=verifier_threshold,
                verify_candidates=verify_candidates,
            )
            if dedupe:
                fingerprint = canonical_json_sha256(record["messages"], ensure_ascii=False)
                if fingerprint in seen:
                    raise ValueError("duplicate prompt/selected response")
                seen.add(fingerprint)
            if generation_source is not None:
                record["metadata"]["distillation"]["generation_source"] = dict(generation_source)
            records.append(record)
        except (TypeError, ValueError) as exc:
            dropped.append(
                {
                    "source_index": index,
                    "source_line": index + 1,
                    "reason": str(exc),
                }
            )
    report = {
        "schema": REJECTION_DISTILLATION_REPORT_SCHEMA,
        "input_records": len(rows),
        "accepted": len(records),
        "accepted_by_supervision": dict(
            Counter(record["metadata"]["distillation"]["supervision"] for record in records)
        ),
        "dataset_fingerprint": canonical_json_sha256(records, ensure_ascii=False),
        "generation_source": generation_source,
        "dropped": len(dropped),
        "selector": selector,
        "require_verifier": require_verifier,
        "verify_candidates": verify_candidates,
        "verifier_threshold": verifier_threshold,
        "dedupe": dedupe,
        "dropped_examples": dropped[:20],
    }
    return records, report


__all__ = [
    "REJECTION_DISTILLATION_SCHEMA",
    "REJECTION_DISTILLATION_REPORT_SCHEMA",
    "build_distilled_sft_dataset",
    "build_distilled_sft_record",
    "records_to_jsonl",
]
