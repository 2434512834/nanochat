"""Shared reporting for evaluation requests."""

import hashlib
import inspect
from pathlib import Path

from nanochat import chat_protocol


def renderer_record(*, tokenizer=None, plain_renderer=None):
    if plain_renderer is not None:
        return {"prompt_template": "bos_plus_plain_text",
                "prompt_renderer_sha256": hashlib.sha256(inspect.getsource(plain_renderer).encode()).hexdigest()}
    return {"prompt_template": "nanochat.render_for_completion",
            "prompt_renderer_sha256": hashlib.sha256(Path(chat_protocol.__file__).read_bytes()).hexdigest(),
            "chat_protocol": chat_protocol.chat_protocol_record(
                getattr(tokenizer, "chat_protocol_version", chat_protocol.CHAT_PROTOCOL_VERSION))}


def context_band(policy, request_tokens):
    """Classify the reserved request window, including generation budget."""
    if request_tokens <= policy.train_context_len:
        return "training"
    if policy.validated_context_len and request_tokens <= policy.validated_context_len:
        return "validated_extension"
    return "unvalidated"


def summarize_bands(items, score="correct"):
    groups = {}
    for item in items:
        if "context_band" not in item:
            continue
        row = groups.setdefault(item["context_band"], {"correct": 0, "total": 0})
        row["correct"] += int(item[score])
        row["total"] += 1
    for row in groups.values():
        row["accuracy"] = row["correct"] / row["total"]
    return groups


def tool_outcomes(samples):
    """Count answers by tool execution state, once per candidate, not per call."""
    groups = {key: {"correct": 0, "total": 0} for key in
              ("no_call", "all_succeeded", "any_failed")}
    for events, correct in samples:
        state = "no_call"
        if events:
            state = "all_succeeded" if all(e["status"] == "success" for e in events) else "any_failed"
        groups[state]["total"] += 1
        groups[state]["correct"] += int(correct)
    for row in groups.values():
        row["accuracy"] = row["correct"] / row["total"] if row["total"] else None
    return groups
