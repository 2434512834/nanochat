"""Data contracts and external verification for multi-domain RLVR.

The contract intentionally contains no executable Python callbacks. Rewards are
derived from small, auditable verifier specifications so a training JSONL can
be inspected, hashed, and reused in evaluation without loading arbitrary code.
"""

from __future__ import annotations

import hashlib
import io
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

from data.parquet_records import iter_records as iter_parquet_records
from nanochat.data_loaders.disk_rows import DiskRows
from nanochat.data_quality.article_lineage import article_isolation, article_keys, record_metadata
from nanochat.data_quality.text_cleaning import semantic_text_key, validate_text_characters

from nanochat.fingerprints import (
    require_unchanged_file_snapshot,
    stable_file_identity,
    strict_json_loads,
)
from tasks.p0_cases import validate_case, verify_case
from nanochat.post_training.reasoning import extract_final_answer, parse_reasoning_trace

DOMAIN_NAMES = frozenset(
    {
        "code",
        "science",
        "math",
        "search",
        "agent",
        "safety",
        "honesty",
        "citation",
    }
)
PROCESS_REWARD_MODES = frozenset({"correct_only", "dense"})


@dataclass(frozen=True)
class DomainVerification:
    correct: bool
    process_score: float
    domain: str
    outcome_verifier: str
    process_checks: int
    passed_process_checks: int
    issues: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.correct, bool):
            raise TypeError("correct must be bool")
        if self.domain not in DOMAIN_NAMES:
            raise ValueError(f"unsupported domain: {self.domain!r}")
        if (
            not math.isfinite(float(self.process_score))
            or not 0.0 <= float(self.process_score) <= 1.0
        ):
            raise ValueError("process_score must be in [0, 1]")
        counts = (self.process_checks, self.passed_process_checks)
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts
        ):
            raise ValueError("process check counts must be non-negative integers")
        if self.passed_process_checks > self.process_checks:
            raise ValueError("passed_process_checks cannot exceed process_checks")


def _case(prompt, verifier):
    # P0's verifier grammar is deliberately shared: a domain label is not a
    # scoring method, and this dummy suite only selects the common grammar.
    return {
        "id": "multidomain",
        "suite": "code_execution",
        "prompt": prompt,
        "verifier": verifier,
        "score_target": "final_answer",
    }


def normalize_record(row: Mapping[str, object], *, source="row") -> dict:
    if not isinstance(row, Mapping):
        raise ValueError(f"{source}: row must be an object")
    domain = row.get("domain")
    if domain not in DOMAIN_NAMES:
        raise ValueError(f"{source}: domain must be one of {', '.join(sorted(DOMAIN_NAMES))}")
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{source}: prompt must be non-empty text")
    validate_text_characters(prompt, source=f"{source}: prompt")
    verifier = row.get("verifier")
    if not isinstance(verifier, Mapping):
        raise ValueError(f"{source}: verifier must be an object")
    # Reuse the P0 verifier validator without duplicating its trusted grammar.
    validate_case(_case(prompt.strip(), verifier), source=source)

    process_checks = row.get("process_checks", [])
    if not isinstance(process_checks, list):
        raise ValueError(f"{source}: process_checks must be a list")
    normalized_checks = []
    for index, check in enumerate(process_checks):
        if not isinstance(check, Mapping) or check.get("target") not in {
            "thinking",
            "answer",
            "completion",
        }:
            raise ValueError(
                f"{source}: process_checks[{index}] needs target thinking, answer, or completion"
            )
        check_verifier = check.get("verifier")
        if not isinstance(check_verifier, Mapping):
            raise ValueError(f"{source}: process_checks[{index}].verifier must be an object")
        validate_case(
            _case(prompt.strip(), check_verifier), source=f"{source}: process_checks[{index}]"
        )
        normalized_checks.append({"target": check["target"], "verifier": dict(check_verifier)})

    record_id = row.get("id", source)
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError(f"{source}: id must be non-empty text")
    system = row.get("system", "")
    if not isinstance(system, str):
        raise ValueError(f"{source}: system must be text")
    target = row.get("target", "")
    if not isinstance(target, str):
        raise ValueError(f"{source}: target must be text when present")
    validate_text_characters(system, source=f"{source}: system")
    validate_text_characters(target, source=f"{source}: target")
    metadata = record_metadata(row, source=source)
    return {
        "id": record_id.strip(),
        "domain": domain,
        "prompt": prompt.strip(),
        "system": system.strip(),
        "verifier": dict(verifier),
        "process_checks": normalized_checks,
        # A cold-start target is optional for RL rollout, but retained for
        # SFT conversion/rejection-sampling provenance.
        "target": target,
        "metadata": dict(metadata),
    }


def load_records_snapshot(
    path: str | Path,
) -> tuple[DiskRows, dict[str, object]]:
    path = Path(path)
    with TemporaryFile() as snapshot:
        identity = stable_file_identity(path, copy_to=snapshot)
        snapshot.seek(0)
        if path.suffix == ".parquet":
            rows = iter_parquet_records(snapshot, stage="rl", source=path)
            records = DiskRows(iter_normalized_records(rows, path=path))
        else:
            with io.TextIOWrapper(snapshot, encoding="utf-8") as lines:
                rows = (
                    (f"{path}:{number}", strict_json_loads(line, source=f"{path}:{number}"))
                    for number, line in enumerate(lines, start=1)
                    if line.strip()
                )
                records = DiskRows(iter_normalized_records(rows, path=path))
    try:
        require_unchanged_file_snapshot(path, identity)
    except BaseException:
        records.close()
        raise
    return records.freeze(), identity


def iter_normalized_records(rows, *, path):
    ids = set()
    for source, row in rows:
        record = normalize_record(row, source=source)
        if record["id"] in ids:
            raise ValueError(f"{source}: duplicate id {record['id']!r}")
        ids.add(record["id"])
        yield record
    if not ids:
        raise ValueError(f"{path}: no multi-domain rows")


def load_records(path: str | Path) -> list[dict]:
    records, _identity = load_records_snapshot(path)
    try:
        return list(records)
    finally:
        records.close()


def conversation_for_record(record: Mapping[str, object]) -> dict:
    messages = []
    if record.get("system"):
        messages.append({"role": "system", "content": record["system"]})
    messages.extend(
        [
            {"role": "user", "content": record["prompt"]},
            {"role": "assistant", "content": record.get("target") or ""},
        ]
    )
    return {"messages": messages, "multidomain_record": dict(record), "metadata": dict(record.get("metadata", {}))}


def verify_completion(record: Mapping[str, object], completion: str) -> DomainVerification:
    if not isinstance(completion, str):
        raise TypeError("completion must be text")
    trace = parse_reasoning_trace(completion, require_thinking=False)
    answer = trace.answer if trace.valid else extract_final_answer(completion)
    outcome = verify_case(_case(str(record["prompt"]), record["verifier"]), answer)
    targets = {"thinking": trace.thinking, "answer": answer, "completion": completion}
    checks = []
    raw_checks = record.get("process_checks", [])
    if not isinstance(raw_checks, list):
        raise ValueError("multidomain process_checks must be a list")
    for index, check in enumerate(raw_checks):
        if not isinstance(check, Mapping):
            raise ValueError(f"multidomain process_checks[{index}] must be an object")
        verifier = check.get("verifier")
        target = check.get("target")
        if not isinstance(verifier, Mapping) or target not in targets:
            raise ValueError(f"multidomain process_checks[{index}] is invalid")
        result = verify_case(_case(str(record["prompt"]), verifier), targets[target])
        checks.append(result)
    passed = sum(result.correct for result in checks)
    score = passed / len(checks) if checks else 0.0
    issues = tuple(outcome.issues) + tuple(issue for result in checks for issue in result.issues)
    return DomainVerification(
        correct=outcome.correct,
        process_score=score,
        domain=str(record["domain"]),
        outcome_verifier=outcome.verifier,
        process_checks=len(checks),
        passed_process_checks=passed,
        issues=issues,
    )


def reward_for_verification(
    verification: DomainVerification,
    *,
    process_reward_weight=0.0,
    process_reward_mode="correct_only",
) -> float:
    if not 0.0 <= process_reward_weight <= 1.0:
        raise ValueError("process_reward_weight must be in [0, 1]")
    if process_reward_mode not in PROCESS_REWARD_MODES:
        raise ValueError(
            "process_reward_mode must be one of " + ", ".join(sorted(PROCESS_REWARD_MODES))
        )
    if process_reward_mode == "dense":
        # A wrong final answer can still contain verified useful steps, but a
        # fully correct outcome remains strictly more valuable than process
        # evidence alone. With no process checks, this reduces to outcome-only.
        return float(verification.correct) + process_reward_weight * verification.process_score
    # Conservative compatibility mode: process checks are auxiliary evidence
    # and incorrect outputs earn no positive reward.
    return float(verification.correct) * (1.0 + process_reward_weight * verification.process_score)


def domain_counts(records: Sequence[Mapping[str, object]]) -> dict[str, int]:
    return dict(sorted(Counter(str(record["domain"]) for record in records).items()))


def held_out_overlap(train_records, val_records):
    """Return exact ID/prompt leakage across RL train and held-out splits."""
    if not train_records or not val_records:
        raise ValueError("train and validation records must both be non-empty")
    train_ids = {str(record["id"]) for record in train_records}
    val_ids = {str(record["id"]) for record in val_records}
    id_overlap = sorted(train_ids & val_ids)

    def prompt_key(record):
        normalized = semantic_text_key(str(record["prompt"]))
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    train_prompts = {}
    val_prompts = {}
    for record in train_records:
        train_prompts.setdefault(prompt_key(record), []).append(str(record["id"]))
    for record in val_records:
        val_prompts.setdefault(prompt_key(record), []).append(str(record["id"]))
    prompt_overlap = [
        {
            "prompt_hash": prompt_hash,
            "train_ids": sorted(train_prompts[prompt_hash]),
            "val_ids": sorted(val_prompts[prompt_hash]),
        }
        for prompt_hash in sorted(set(train_prompts) & set(val_prompts))
    ]
    def article_rows(records):
        for record in records:
            source = str(record["id"])
            yield source, article_keys(record_metadata(record, source=source), source=source)

    return {
        "id_overlap": id_overlap,
        "prompt_overlap": prompt_overlap,
        "article_isolation": article_isolation(article_rows(train_records), article_rows(val_records)),
    }


def require_held_out_split(train_records, val_records, *, require_lineage=False):
    overlap = held_out_overlap(train_records, val_records)
    isolation = overlap["article_isolation"]
    if overlap["id_overlap"] or overlap["prompt_overlap"] or isolation["conflicts"]:
        raise ValueError(
            "multidomain train/validation leakage: "
            f"id_overlap={len(overlap['id_overlap'])}, "
            f"prompt_overlap={len(overlap['prompt_overlap'])}, "
            f"article_overlap={len(isolation['conflicts'])}; {isolation['conflicts'][:3]}"
        )
    if require_lineage and any(isolation["missing_lineage"].values()):
        raise ValueError(f"RL article lineage missing: {isolation['missing_lineage']}")
    return overlap
