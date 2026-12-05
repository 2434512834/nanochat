"""Build deterministic SFT mixtures from verifiable local data sources."""

from __future__ import annotations

import json
import math
import random
from array import array
from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import islice
from pathlib import Path

from data.sft.records import iter_records
from nanochat.data_loaders.disk_rows import DiskRows
from nanochat.data_quality.text_cleaning import DEFAULT_SFT_TEXT_PROFILE
from nanochat.fingerprints import canonical_json_sha256
from nanochat.post_training.sft_records import normalize_record
from tasks.verifiers import DEFAULT_VERIFIER_REGISTRY

VERIFIABLE_SFT_CONFIG_SCHEMA = "nanochat.verifiable_sft_mixture_config.v1"
VERIFIABLE_SFT_REPORT_SCHEMA = "nanochat.verifiable_sft_mixture_report.v1"
_VERIFIER_KEYS = (
    "verifier",
    "expected",
    "expected_answer",
    "final_answer",
    "canonical_answer",
    "test",
    "tests",
    "test_list",
    "unit_tests",
    "process_checks",
)


def _require_mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _positive_int(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    elif value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _require_bool(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a JSON boolean")
    return value


def _finite_weight(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _source_domain(row, spec):
    domain = spec.get("domain")
    if isinstance(domain, str) and domain.strip():
        return domain.strip()
    metadata = row.get("metadata")
    if isinstance(metadata, Mapping):
        for key in ("domain", "subject", "category"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    for key in ("domain", "subject", "category"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "general"


def _mapping_has_verifier_evidence(row):
    for key in _VERIFIER_KEYS:
        value = row.get(key)
        if value is None:
            continue
        if isinstance(value, (str, list, tuple, Mapping)) and len(value) == 0:
            continue
        return True


def _has_verifier_evidence(row):
    if _mapping_has_verifier_evidence(row):
        return True
    metadata = row.get("metadata")
    return isinstance(metadata, Mapping) and _mapping_has_verifier_evidence(metadata)


def _verification_status(row, messages, has_evidence):
    """Check a declarative rule against the final user/assistant pair."""
    if not has_evidence:
        return "missing_material"
    metadata = row.get("metadata")
    metadata_spec = metadata.get("verifier") if isinstance(metadata, Mapping) else None
    spec = row.get("verifier", metadata_spec)
    if spec is None:
        return "material_only"
    try:
        binding = DEFAULT_VERIFIER_REGISTRY.build(spec, online_safe_only=True)
    except (TypeError, ValueError):
        return "invalid_or_unsupported_rule"
    if binding is None:
        return "material_only"
    if len(messages) < 2 or messages[-1]["role"] != "assistant" or messages[-2]["role"] != "user":
        return "valid_rule_without_target"
    try:
        result = binding.verify(messages[-2]["content"], messages[-1]["content"])
    except (ArithmeticError, TypeError, ValueError):
        return "verification_error"
    return "passed" if result.correct else "failed"


def _normalize_source_spec(spec, index):
    spec = _require_mapping(spec, f"sources[{index}]")
    path = spec.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"sources[{index}].path must be non-empty text")
    normalized = {
        "path": path.strip(),
        "domain": spec.get("domain", ""),
        "format": spec.get("format", "auto"),
        "text_profile": spec.get("text_profile", DEFAULT_SFT_TEXT_PROFILE),
        "limit": _positive_int(spec.get("limit", 0), f"sources[{index}].limit", allow_zero=True),
        "require_verifier": _require_bool(
            spec.get("require_verifier", False),
            f"sources[{index}].require_verifier",
        ),
        "require_verified": _require_bool(
            spec.get("require_verified", False),
            f"sources[{index}].require_verified",
        ),
    }
    if normalized["format"] not in {"auto", "messages", "sharegpt", "prompt_completion"}:
        raise ValueError(f"sources[{index}].format is unsupported")
    return normalized


def _iter_source_records(spec, report):
    raw_rows = iter_records(spec["path"])
    if spec["limit"] > 0:
        raw_rows = islice(raw_rows, spec["limit"])
    for row_index, (_, row) in enumerate(raw_rows):
        report["loaded"] += 1
        source = f"{spec['path']}:{row_index + 1}"
        try:
            has_evidence = _has_verifier_evidence(row)
            if spec["require_verifier"] and not has_evidence:
                raise ValueError("missing verifier evidence")
            normalized = normalize_record(
                row,
                fmt=spec["format"],
                source=source,
                text_profile=spec["text_profile"],
            )
            verification_status = _verification_status(row, normalized["messages"], has_evidence)
            if spec["require_verified"] and verification_status != "passed":
                raise ValueError(f"verification did not pass: {verification_status}")
            domain = _source_domain(row, spec)
            normalized = dict(normalized)
            metadata = dict(
                normalized.get("metadata", {})
                if isinstance(normalized.get("metadata"), Mapping)
                else {}
            )
            metadata.update(
                {
                    "domain": domain,
                    "source_path": str(Path(spec["path"]).resolve(strict=False)),
                    "source_index": row_index,
                    "verifiable": has_evidence,
                    "verification_status": verification_status,
                }
            )
            normalized["metadata"] = metadata
            options = dict(normalized.get("sft_options", {}))
            options.setdefault("source", f"verifiable_sft:{domain}")
            options.setdefault("truncation", "error")
            normalized["sft_options"] = options
        except Exception as exc:
            report["rejected"] += 1
            if len(report["rejected_examples"]) < 20:
                report["rejected_examples"].append({"source_index": row_index, "reason": str(exc)})
            continue
        fingerprint = canonical_json_sha256(
            {"messages": normalized["messages"]},
            ensure_ascii=False,
        )
        report["accepted"] += 1
        yield normalized, domain, fingerprint


def _target_counts(domains, weights, total):
    if not weights:
        return {}
    normalized = {
        str(key): _finite_weight(value, f"domain_weights[{key!r}]")
        for key, value in weights.items()
    }
    if any(domain not in domains for domain in normalized):
        missing = sorted(set(normalized) - set(domains))
        raise ValueError(f"domain_weights reference unavailable domains: {missing}")
    weight_sum = sum(normalized.values())
    if weight_sum <= 0.0:
        raise ValueError("domain_weights must have positive total weight")
    raw = {domain: total * weight / weight_sum for domain, weight in normalized.items()}
    counts = {domain: int(math.floor(value)) for domain, value in raw.items()}
    remainder = total - sum(counts.values())
    ranked = sorted(raw, key=lambda domain: (raw[domain] - counts[domain], domain), reverse=True)
    for domain in ranked[:remainder]:
        counts[domain] += 1
    return counts


def _sample_items(items, count, rng, *, allow_repeat):
    if count <= len(items):
        selected = array("Q", items)
        rng.shuffle(selected)
        return selected[:count], 0
    if not allow_repeat:
        raise ValueError(f"requested {count} examples but only {len(items)} are available")
    if not items:
        raise ValueError("cannot repeat an empty domain")
    selected = array("Q")
    while len(selected) < count:
        chunk = array("Q", items)
        rng.shuffle(chunk)
        remaining = count - len(selected)
        selected.extend(chunk[:remaining])
    return selected, max(0, count - len(items))


def build_verifiable_sft_mixture(config):
    config = _require_mapping(config, "config")
    if config.get("schema") != VERIFIABLE_SFT_CONFIG_SCHEMA:
        raise ValueError(f"config.schema must be {VERIFIABLE_SFT_CONFIG_SCHEMA}")
    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("config.sources must be a non-empty list")
    min_examples = _positive_int(config.get("min_examples", 50_000), "min_examples")
    max_examples = _positive_int(config.get("max_examples", 200_000), "max_examples")
    target_examples = _positive_int(config.get("target_examples", min_examples), "target_examples")
    if min_examples > max_examples:
        raise ValueError("min_examples cannot exceed max_examples")
    if not min_examples <= target_examples <= max_examples:
        raise ValueError("target_examples must be between min_examples and max_examples")
    allow_repeat = _require_bool(config.get("allow_repeat", False), "allow_repeat")
    seed = _positive_int(config.get("seed", 42), "seed", allow_zero=True)
    rng = random.Random(seed)

    deduped = DiskRows()
    by_domain = defaultdict(lambda: array("Q"))
    seen = set()
    source_reports = []
    total_loaded = 0
    for index, source_spec in enumerate(sources):
        spec = _normalize_source_spec(source_spec, index)
        source_report = {
                "path": str(Path(spec["path"]).resolve(strict=False)),
                "domain": spec["domain"] or "auto",
                "loaded": 0,
                "accepted": 0,
                "rejected": 0,
                "rejected_examples": [],
                "require_verifier": spec["require_verifier"],
                "require_verified": spec["require_verified"],
        }
        for record, domain, fingerprint in _iter_source_records(spec, source_report):
            if fingerprint not in seen:
                seen.add(fingerprint)
                by_domain[domain].append(len(deduped))
                deduped.append(record)
        source_reports.append(source_report)
        total_loaded += source_report["loaded"]
    deduped.flush()
    if len(deduped) < min_examples and not allow_repeat:
        raise ValueError(
            f"deduped examples {len(deduped)} below min_examples={min_examples}; "
            "add data or pass allow_repeat=true for a smoke run"
        )
    domain_weights = config.get("domain_weights", {})
    if domain_weights is not None and not isinstance(domain_weights, Mapping):
        raise ValueError("domain_weights must be an object")
    counts = _target_counts(set(by_domain), domain_weights or {}, target_examples)
    selected = array("Q")
    repeated_examples = 0
    if counts:
        for domain, count in sorted(counts.items()):
            domain_items, repeated = _sample_items(
                by_domain[domain], count, rng, allow_repeat=allow_repeat
            )
            selected.extend(domain_items)
            repeated_examples += repeated
    else:
        selected, repeated_examples = _sample_items(
            range(len(deduped)), target_examples, rng, allow_repeat=allow_repeat
        )
    rng.shuffle(selected)
    records = DiskRows(deduped[index] for index in selected)
    unique_records = len(deduped)
    deduped.close()
    domains = Counter()
    verification_status_counts = Counter()
    verifiable = 0
    for record in records:
        metadata = record["metadata"]
        domains[metadata["domain"]] += 1
        verification_status_counts[metadata["verification_status"]] += 1
        verifiable += bool(metadata["verifiable"])
    domain_counts = dict(sorted(domains.items()))
    report = {
        "schema": VERIFIABLE_SFT_REPORT_SCHEMA,
        "status": "ok",
        "target_examples": target_examples,
        "min_examples": min_examples,
        "max_examples": max_examples,
        "records": len(records),
        "loaded_rows": total_loaded,
        "deduped_examples": unique_records,
        "duplicate_examples": sum(item["accepted"] for item in source_reports) - unique_records,
        "repeated_examples": repeated_examples,
        "verifiable_examples": verifiable,
        "verifiable_rate": verifiable / len(records) if records else 0.0,
        "verification_status_counts": dict(sorted(verification_status_counts.items())),
        "verified_examples": verification_status_counts["passed"],
        "verified_rate": verification_status_counts["passed"] / len(records) if records else 0.0,
        "domain_counts": domain_counts,
        "source_reports": source_reports,
        "allow_repeat": allow_repeat,
        "seed": seed,
    }
    return records, report


def load_verifiable_sft_config(path):
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    return _require_mapping(config, str(path))


__all__ = [
    "VERIFIABLE_SFT_CONFIG_SCHEMA",
    "VERIFIABLE_SFT_REPORT_SCHEMA",
    "build_verifiable_sft_mixture",
    "load_verifiable_sft_config",
]
