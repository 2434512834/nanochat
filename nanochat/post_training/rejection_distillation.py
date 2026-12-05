"""Build SFT rows from rejection-sampling rollouts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from nanochat.data_quality.article_lineage import record_metadata
from nanochat.data_loaders.disk_rows import DiskRows
from nanochat.fingerprints import canonical_json_sha256
from nanochat.report_artifacts import records_to_jsonl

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
    value = float(value)
    return value if value == value and value not in (float("inf"), float("-inf")) else default


def _first_text(record, keys):
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _candidate_text(candidate):
    if isinstance(candidate, str):
        text = candidate.strip()
    elif isinstance(candidate, Mapping):
        text = _first_text(candidate, _TEXT_KEYS)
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
            normalized.append({"role": role, "content": content})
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


def _candidate_verifier_score(candidate):
    if not isinstance(candidate, Mapping):
        return None
    for key in ("verifier_score", "verification_score", "score"):
        value = _as_float(candidate.get(key))
        if value is not None:
            return value
    if isinstance(candidate.get("correct"), bool):
        return 1.0 if candidate["correct"] else 0.0
    verification = candidate.get("verification")
    if isinstance(verification, Mapping):
        value = _as_float(verification.get("score"))
        if value is not None:
            return value
        if isinstance(verification.get("correct"), bool):
            return 1.0 if verification["correct"] else 0.0
    return None


def _select_candidate(candidates, *, selector, length_penalty):
    completions = tuple(_candidate_text(candidate) for candidate in candidates)
    verifier_scores = _candidate_scores(
        candidates, ("verifier_score", "verification_score", "score")
    )
    prm_scores = _candidate_scores(candidates, ("prm_score", "process_score", "process_reward"))
    confidence_scores = _candidate_scores(
        candidates, ("confidence_score", "confidence", "rm_score", "reward")
    )
    if selector in {"verifier", "hybrid"} and verifier_scores is not None:
        base_scores = verifier_scores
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
    selected_index = max(range(len(scores)), key=lambda index: (scores[index], -index))
    return _Selection(selected_index, selector, scores), completions


def build_distilled_sft_record(
    row,
    *,
    source_line=None,
    selector="hybrid",
    length_penalty=0.0,
    require_verifier=False,
    verifier_threshold=1.0,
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
    prompt_messages = _conversation_messages(row)
    selection, completions = _select_candidate(
        candidates, selector=selector, length_penalty=length_penalty
    )
    selected_candidate = candidates[selection.selected_index]
    verifier_score = _candidate_verifier_score(selected_candidate)
    if require_verifier and (verifier_score is None or verifier_score < verifier_threshold):
        raise ValueError("selected candidate does not pass verifier threshold")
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
        "selected_verifier_score": verifier_score,
    }
    return {
        "messages": prompt_messages + [{"role": "assistant", "content": selected_text}],
        "sft_options": {
            "source": "rejection_sampling_distillation",
            "truncation": "error",
        },
        "metadata": {
            **record_metadata(row, source=f"distillation row {source_line}"),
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
):
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise TypeError("rows must be an iterable of mappings")
    records = DiskRows()
    dropped = []
    dropped_count = input_count = 0
    seen = set()
    for index, row in enumerate(rows):
        input_count += 1
        try:
            record = build_distilled_sft_record(
                row,
                source_line=index + 1,
                selector=selector,
                length_penalty=length_penalty,
                require_verifier=require_verifier,
                verifier_threshold=verifier_threshold,
            )
            if dedupe:
                fingerprint = canonical_json_sha256(record["messages"], ensure_ascii=False)
                if fingerprint in seen:
                    raise ValueError("duplicate prompt/selected response")
                seen.add(fingerprint)
        except Exception as exc:
            dropped_count += 1
            if len(dropped) < 20:
                dropped.append({
                    "source_index": index,
                    "source_line": index + 1,
                    "reason": str(exc),
                })
            continue
        records.append(record)
    records.flush()
    report = {
        "schema": REJECTION_DISTILLATION_REPORT_SCHEMA,
        "input_records": input_count,
        "accepted": len(records),
        "dropped": dropped_count,
        "selector": selector,
        "require_verifier": require_verifier,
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
