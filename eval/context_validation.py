"""Publish conservative, opt-in runtime limits from trusted local probe reports."""
from collections import Counter
from dataclasses import replace
import hashlib
import json

from eval.context_probes import KINDS, POSITIONS, PROBE_VERSION, SCORING_RULES_VERSION, summarize_probes
from nanochat.context_policy import resolve_context_policy


def validation_record(model, tokenizer, meta, report):
    """Require a complete passing sweep. Only observed prompt lengths count."""
    from nanochat.checkpoint_manager import tokenizer_sha256
    protocol, rows = report["protocol"], report["items"]
    candidate = protocol["candidate_max_len"]
    train = model.config.sequence_len
    repeats = protocol["repeats"]
    targets = protocol["target_input_lengths"]
    budget = protocol["max_new_tokens"]
    if (not meta.get("tokenizer_verified") or not meta.get("checkpoint_id")
            or protocol["checkpoint_id"] != meta["checkpoint_id"]
            or protocol["tokenizer_sha256"] != tokenizer_sha256(tokenizer)
            or protocol["version"] != PROBE_VERSION
            or protocol["scoring_rules_version"] != SCORING_RULES_VERSION
            or protocol["train_context_len"] != train
            or protocol["attention_backend"] != model.attention_backend
            or protocol["compute_dtype"] != str(model.cos.dtype)):
        raise ValueError("Validation report does not match the loaded checkpoint or runtime")
    if (type(candidate) is not int or candidate <= train or type(budget) is not int or budget < 1
            or type(repeats) is not int or repeats < 1 or not targets
            or targets != sorted(set(targets)) or targets[-1] + budget != candidate
            or any(type(t) is not int or t < 1 for t in targets)):
        raise ValueError("Invalid candidate validation protocol")
    trial = resolve_context_policy(model.config, meta, validation_mode=True, candidate_max_len=candidate)
    trial.check_request(targets[-1], budget, model=model)
    expected = Counter({(t, p, k): repeats for t in targets for p in POSITIONS for k in KINDS})
    if Counter((r["target_input_tokens"], r["position"], r["kind"]) for r in rows) != expected:
        return None
    if len({r["id"] for r in rows}) != len(rows):
        return None
    if any(r["status"] != "scored" or r["truncated"] or r["finish_reason"] != "eos"
           or not 0 < r["actual_input_tokens"] <= r["target_input_tokens"]
           or r["max_new_tokens"] != budget or r["context_limit"] != candidate for r in rows):
        return None
    summary = report["summary"]
    accuracy = summary["accuracy_threshold"]
    minimum = summary["min_cases_per_position"]
    if not .8 <= accuracy <= 1 or minimum < 8:
        return None
    checked = summarize_probes(rows, accuracy_threshold=accuracy, min_cases_per_position=minimum)
    if not all(row["passes_probe_threshold"] for row in checked["by_target_length"].values()):
        return None
    limit = checked["largest_passing_actual_input_tokens"]
    if not limit or limit <= train:
        return None
    evidence = json.dumps([protocol, rows, accuracy, minimum], sort_keys=True, allow_nan=False,
                          separators=(",", ":")).encode()
    return dict(protocol_version=f"retrieval-v{PROBE_VERSION}", validated_context_len=limit,
                checkpoint_id=meta["checkpoint_id"], tokenizer_sha256=protocol["tokenizer_sha256"],
                window_sizes=[list(w) for w in model.window_sizes],
                rope_capacity=getattr(model, "rotary_capacity", model.cos.size(1)),
                attention_backend=model.attention_backend, evidence_sha256=hashlib.sha256(evidence).hexdigest())


def apply_validation_report(model, tokenizer, meta, report):
    try:
        record = validation_record(model, tokenizer, meta, report)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Malformed context validation report") from error
    if not record or record != report.get("validation_record"):
        raise ValueError("Context validation failed or evidence changed")
    length = record["validated_context_len"]
    policy = replace(model.context_policy, runtime_max_len=length, validated_context_len=length,
                     validation_mode=False, validation_record=record, checkpoint_id=meta["checkpoint_id"])
    policy.check_sequence_len(length, model=model)
    return policy
