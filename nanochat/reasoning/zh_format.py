"""Shared JSON contracts for public candidate checks and subsequent blind scoring."""
import json

from nanochat.training_routes.admission import parse_training_row

REASONING_FIELDS = {
    "answer_first": ("answer", "steps", "evidence"),
    "evidence_first": ("evidence", "steps", "answer"),
}


def strings(values):
    return isinstance(values, list) and all(isinstance(x, str) and x.strip() for x in values)


def object_answer(text):
    """Reject duplicate keys, nonfinite numbers and escaped lone surrogates."""
    try:
        value = parse_training_row(text)
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf8")
        return value
    except (ValueError, RecursionError):
        return None


def valid_format(kind, value):
    if not isinstance(value, dict):
        return False
    if kind == "json":
        return True
    answer = value.get("answer")
    if not isinstance(answer, str) or not answer.strip() or not strings(value.get("evidence")):
        return False
    if kind == "evidence":
        return set(value) == {"answer", "evidence"}
    if kind == "reasoning":
        return set(value) == {"answer", "steps", "evidence"} and strings(value["steps"])
    confidence = value.get("confidence")
    return (kind == "reliability" and set(value) == {"answer", "confidence", "evidence"}
            and type(confidence) in (int, float) and 0 <= confidence <= 1)
