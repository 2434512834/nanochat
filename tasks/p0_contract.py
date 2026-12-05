"""Build P0 run contracts from authenticated training/evaluation artifacts.

The fairness fields are derived, not accepted as free-form CLI strings. This
prevents a contract from claiming seed/data/token counts that the checkpoint
did not actually use.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path

from nanochat.runtime.checkpoint_manager import (
    CHECKPOINT_SHA256_KEY,
    DISTRIBUTED_CHECKPOINT_FORMAT,
    load_distributed_checkpoint_metadata,
    normalize_checkpoint_metadata_for_state_dict,
    normalize_parent_checkpoint,
)
from nanochat.common import safe_torch_load
from nanochat.data_loaders.dataset import load_parquet_split_paths
from nanochat.data_quality.data_safety import BLOCKING_CATEGORIES, BLOCKING_SEVERITIES
from nanochat.data_quality.unicode_controls import UNICODE_POLICY_VERSION
from nanochat.data_quality.data_integrity import validate_pretrain_text_parquet_manifest
from tasks.eval_artifacts import (
    create_report_attestation,
    file_sha256,
    stable_file_snapshot,
    verify_report_attestation,
)
from nanochat.fingerprints import (
    benchmark_file_set_fingerprint_from_entries,
    content_file_set_fingerprint_from_entries,
    is_sha256_fingerprint,
    require_unchanged_file_snapshot,
    strict_json_loads,
    tokenizer_fingerprint,
    validate_report_fingerprint,
)
from tasks.p0_manifest import sha256_file, verify_manifest

RUN_CONTRACT_SCHEMA = "nanochat.eval_run_contract.v4"
PRETRAIN_AUDIT_SCHEMA = "nanochat.pretrain_data_audit.v3"
PRETRAIN_AUDIT_POLICY_SCHEMA = "nanochat.pretrain_data_audit_policy.v2"
MAX_WITHIN_SPLIT_DUPLICATE_RATIO = 0.01
MAX_LOW_QUALITY_TEMPLATE_RATIO = 0.05
FORMAL_MIN_NEAR_DUPLICATE_HAMMING = 12


def _load_object(
    path: str | Path,
    label: str,
) -> tuple[dict, Path, dict[str, object]]:
    path = Path(path)
    payload_bytes, identity = stable_file_snapshot(path)
    payload = strict_json_loads(payload_bytes, source=path)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: {label} must be a JSON object")
    return payload, path, identity


def _bind_checkpoint_metadata_to_weights(meta: dict, meta_path: Path) -> dict:
    """Bind model_config to checkpoint tensor structure and content identity."""
    if meta.get("checkpoint_format") == DISTRIBUTED_CHECKPOINT_FORMAT:
        step = meta.get("checkpoint_step_selector")
        return load_distributed_checkpoint_metadata(
            meta_path.parent.parent,
            step,
            distributed_backend=meta.get("distributed_backend"),
        )
    match = re.fullmatch(r"meta_(.+)\.json", meta_path.name)
    if match is None:
        raise ValueError(f"{meta_path}: cannot locate model weights for architecture verification")
    model_path = meta_path.with_name(f"model_{match.group(1)}.pt")
    if not model_path.is_file():
        raise FileNotFoundError(f"{meta_path}: checkpoint weights not found: {model_path}")
    checkpoint_sha256 = file_sha256(model_path)
    model_state = safe_torch_load(model_path, map_location="meta")
    if file_sha256(model_path) != checkpoint_sha256:
        raise RuntimeError(f"{model_path}: checkpoint changed while it was being verified")
    normalized = normalize_checkpoint_metadata_for_state_dict(
        meta,
        model_state,
        source=str(meta_path),
    )
    normalized[CHECKPOINT_SHA256_KEY] = checkpoint_sha256
    return normalized


def _sha256_prefixed(value: object, label: str) -> str:
    if not is_sha256_fingerprint(value):
        raise ValueError(f"{label} must be a sha256: content fingerprint")
    assert isinstance(value, str)
    return value


def _audit_mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _audit_nonnegative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _audit_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _audit_positive_int(value: object, label: str) -> int:
    value = _audit_int(value, label)
    if value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _audit_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _audit_expect(actual: object, expected: object, label: str) -> None:
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(
            f"{label} is inconsistent with audit evidence: expected {expected!r}, got {actual!r}"
        )


def _audit_ratio(value: object, expected: float, label: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not math.isclose(float(value), expected, rel_tol=0.0, abs_tol=1e-15)
    ):
        raise ValueError(
            f"{label} is inconsistent with audit evidence: expected {expected!r}, got {value!r}"
        )


def _validate_audit_policy(
    payload: Mapping[str, object],
    *,
    source: Path,
    required: bool,
) -> Mapping[str, object] | None:
    """Validate the complete scanner policy needed for byte-level P0 replay."""
    raw_policy = payload.get("audit_policy")
    if raw_policy is None:
        if required:
            raise ValueError(
                f"{source}.audit_policy is required for formal P0 primitive replay"
            )
        return None
    policy = _audit_mapping(raw_policy, f"{source}.audit_policy")
    required_fields = {
        "schema",
        "max_train_shards",
        "max_row_groups_per_shard",
        "max_docs_per_split",
        "max_chars_per_doc",
        "prefix_chars",
        "near_duplicate_hamming",
        "near_duplicate_jaccard",
        "simhash_bits",
        "simhash_bands",
        "within_split_duplicate_ratio_limit",
        "low_quality_template_ratio_limit",
        "allow_partial_corpus",
        "max_audit_memory_bytes",
        "max_similarity_docs_per_split",
        "row_batch_size",
        "normalization",
        "reserved_token_policy",
        "content_safety_scanner",
        "unicode_format_control_policy",
        "content_safety_blocking_severities",
        "content_safety_blocking_categories",
        "low_quality_template_policy",
        "benchmark_reference_parser",
    }
    if set(policy) != required_fields:
        raise ValueError(
            f"{source}.audit_policy fields mismatch: "
            f"missing={sorted(required_fields - set(policy))}, "
            f"unexpected={sorted(set(policy) - required_fields)}"
        )
    _audit_expect(
        policy.get("schema"),
        PRETRAIN_AUDIT_POLICY_SCHEMA,
        f"{source}.audit_policy.schema",
    )
    for field in (
        "max_train_shards",
        "max_row_groups_per_shard",
        "max_docs_per_split",
    ):
        _audit_int(policy.get(field), f"{source}.audit_policy.{field}")
    _audit_positive_int(
        policy.get("max_chars_per_doc"),
        f"{source}.audit_policy.max_chars_per_doc",
    )
    _audit_positive_int(
        policy.get("prefix_chars"),
        f"{source}.audit_policy.prefix_chars",
    )
    hamming = _audit_nonnegative_int(
        policy.get("near_duplicate_hamming"),
        f"{source}.audit_policy.near_duplicate_hamming",
    )
    if hamming >= 16:
        raise ValueError(f"{source}.audit_policy.near_duplicate_hamming must be < 16")
    if hamming < FORMAL_MIN_NEAR_DUPLICATE_HAMMING:
        raise ValueError(
            f"{source}.audit_policy.near_duplicate_hamming must be >= "
            f"{FORMAL_MIN_NEAR_DUPLICATE_HAMMING} for eligibility replay"
        )
    _audit_ratio(
        policy.get("near_duplicate_jaccard"),
        0.80,
        f"{source}.audit_policy.near_duplicate_jaccard",
    )
    _audit_expect(policy.get("simhash_bits"), 64, f"{source}.audit_policy.simhash_bits")
    _audit_expect(policy.get("simhash_bands"), 16, f"{source}.audit_policy.simhash_bands")
    _audit_ratio(
        policy.get("within_split_duplicate_ratio_limit"),
        MAX_WITHIN_SPLIT_DUPLICATE_RATIO,
        f"{source}.audit_policy.within_split_duplicate_ratio_limit",
    )
    _audit_ratio(
        policy.get("low_quality_template_ratio_limit"),
        MAX_LOW_QUALITY_TEMPLATE_RATIO,
        f"{source}.audit_policy.low_quality_template_ratio_limit",
    )
    _audit_bool(
        policy.get("allow_partial_corpus"),
        f"{source}.audit_policy.allow_partial_corpus",
    )
    memory_limit = _audit_positive_int(
        policy.get("max_audit_memory_bytes"),
        f"{source}.audit_policy.max_audit_memory_bytes",
    )
    if memory_limit < 2:
        raise ValueError(f"{source}.audit_policy.max_audit_memory_bytes must be >= 2")
    _audit_nonnegative_int(
        policy.get("max_similarity_docs_per_split"),
        f"{source}.audit_policy.max_similarity_docs_per_split",
    )
    _audit_positive_int(
        policy.get("row_batch_size"),
        f"{source}.audit_policy.row_batch_size",
    )
    _audit_expect(
        policy.get("normalization"),
        "NFC+casefold+whitespace-collapse",
        f"{source}.audit_policy.normalization",
    )
    corpus_layout = _audit_mapping(payload.get("corpus_layout"), f"{source}.corpus_layout")
    custom_manifest = corpus_layout.get("custom_manifest")
    fim = (
        _audit_mapping(custom_manifest, f"{source}.corpus_layout.custom_manifest").get("fim")
        if custom_manifest is not None else None
    )
    fim_enabled = bool(isinstance(fim, Mapping) and fim.get("enabled") is True)
    _audit_expect(
        policy.get("reserved_token_policy"),
        (
            "authenticated_manifest_allows_fim_tokens"
            if fim_enabled
            else "reject_all_reserved_tokens"
        ),
        f"{source}.audit_policy.reserved_token_policy",
    )
    _audit_expect(
        policy.get("unicode_format_control_policy"), UNICODE_POLICY_VERSION,
        f"{source}.audit_policy.unicode_format_control_policy",
    )
    _audit_expect(
        policy.get("content_safety_scanner"),
        "nanochat.data_safety.scan_text_safety.v1",
        f"{source}.audit_policy.content_safety_scanner",
    )
    _audit_expect(
        policy.get("content_safety_blocking_severities"),
        list(BLOCKING_SEVERITIES),
        f"{source}.audit_policy.content_safety_blocking_severities",
    )
    _audit_expect(
        policy.get("content_safety_blocking_categories"),
        list(BLOCKING_CATEGORIES),
        f"{source}.audit_policy.content_safety_blocking_categories",
    )
    _audit_expect(
        policy.get("low_quality_template_policy"),
        "nanochat.pretrain_low_quality_template.v1",
        f"{source}.audit_policy.low_quality_template_policy",
    )
    _audit_expect(
        policy.get("benchmark_reference_parser"),
        "nanochat.pretrain_benchmark_records.v1",
        f"{source}.audit_policy.benchmark_reference_parser",
    )

    scope = _audit_mapping(payload.get("audit_scope"), f"{source}.audit_scope")
    for field in (
        "max_train_shards",
        "max_row_groups_per_shard",
        "max_docs_per_split",
        "max_similarity_docs_per_split",
        "row_batch_size",
    ):
        _audit_expect(
            policy.get(field),
            scope.get(field),
            f"{source}.audit_policy.{field}",
        )
    _audit_expect(
        policy.get("near_duplicate_hamming"),
        payload.get("near_duplicate_hamming_threshold"),
        f"{source}.audit_policy.near_duplicate_hamming",
    )
    _audit_expect(
        policy.get("normalization"),
        payload.get("normalization"),
        f"{source}.audit_policy.normalization",
    )
    _audit_expect(
        policy.get("allow_partial_corpus"),
        _audit_mapping(payload.get("corpus_layout"), f"{source}.corpus_layout").get(
            "allow_partial_corpus"
        ),
        f"{source}.audit_policy.allow_partial_corpus",
    )
    _audit_expect(
        policy.get("max_audit_memory_bytes"),
        _audit_mapping(payload.get("audit_memory"), f"{source}.audit_memory").get(
            "limit_bytes"
        ),
        f"{source}.audit_policy.max_audit_memory_bytes",
    )
    return policy


def _validated_benchmark_replay_paths(
    payload: Mapping[str, object],
    *,
    source: Path,
) -> list[str]:
    """Authenticate concrete benchmark files and bind them to portable entries."""
    raw_receipts = payload.get("benchmark_replay_files")
    if not isinstance(raw_receipts, list) or not raw_receipts:
        raise ValueError(
            f"{source}.benchmark_replay_files must contain concrete P0 replay receipts"
        )
    expected_entries = payload.get("benchmark_fingerprint_files")
    if not isinstance(expected_entries, list) or not expected_entries:
        raise ValueError(f"{source}.benchmark_fingerprint_files must be non-empty for P0")

    replay_paths: list[str] = []
    reconstructed_entries: list[dict[str, object]] = []
    seen_paths: set[str] = set()
    seen_relative_paths: set[str] = set()
    required_fields = {"relative_path", "path", "bytes", "sha256"}
    for index, raw_receipt in enumerate(raw_receipts):
        if not isinstance(raw_receipt, Mapping) or set(raw_receipt) != required_fields:
            raise ValueError(
                f"{source}.benchmark_replay_files[{index}] must contain exactly "
                f"{sorted(required_fields)}"
            )
        relative_path = raw_receipt.get("relative_path")
        path_value = raw_receipt.get("path")
        byte_count = _audit_nonnegative_int(
            raw_receipt.get("bytes"),
            f"{source}.benchmark_replay_files[{index}].bytes",
        )
        digest = _sha256_prefixed(
            raw_receipt.get("sha256"),
            f"{source}.benchmark_replay_files[{index}].sha256",
        )
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError(
                f"{source}.benchmark_replay_files[{index}].relative_path must be non-empty"
            )
        if not isinstance(path_value, str) or not path_value or not Path(path_value).is_absolute():
            raise ValueError(
                f"{source}.benchmark_replay_files[{index}].path must be absolute"
            )
        if path_value in seen_paths:
            raise ValueError(f"{source}.benchmark_replay_files contains duplicate paths")
        if relative_path in seen_relative_paths:
            raise ValueError(
                f"{source}.benchmark_replay_files contains duplicate relative paths"
            )
        seen_paths.add(path_value)
        seen_relative_paths.add(relative_path)
        _data, actual_identity = stable_file_snapshot(path_value)
        expected_identity = {
            "path": path_value,
            "bytes": byte_count,
            "sha256": digest,
        }
        _audit_expect(
            actual_identity,
            expected_identity,
            f"{source}.benchmark_replay_files[{index}]",
        )
        replay_paths.append(path_value)
        reconstructed_entries.append(
            {
                "relative_path": relative_path,
                "bytes": byte_count,
                "sha256": digest.removeprefix("sha256:"),
            }
        )

    reconstructed_entries.sort(key=lambda item: str(item["relative_path"]))
    sorted_expected_entries = sorted(
        expected_entries,
        key=lambda item: str(item.get("relative_path")) if isinstance(item, Mapping) else "",
    )
    _audit_expect(
        reconstructed_entries,
        sorted_expected_entries,
        f"{source}.benchmark_replay_files portable identities",
    )
    replay_fingerprint = benchmark_file_set_fingerprint_from_entries(reconstructed_entries)
    _audit_expect(
        replay_fingerprint,
        payload.get("benchmark_fingerprint"),
        f"{source}.benchmark_replay_files fingerprint",
    )
    return replay_paths


def _load_full_p0_audit_evidence(
    payload: Mapping[str, object],
    *,
    source: Path,
    require_p0_identity: bool,
) -> tuple[Mapping[str, object], Path]:
    """Select the report whose primitive counters claim full-corpus coverage."""
    scope = _audit_mapping(payload.get("audit_scope"), f"{source}.audit_scope")
    if scope.get("integrity_full_scan") is True and scope.get("similarity_full_scan") is True:
        return payload, source

    prior = _audit_mapping(payload.get("prior_full_audit"), f"{source}.prior_full_audit")
    prior_path_value = prior.get("path")
    if not isinstance(prior_path_value, str) or not prior_path_value:
        raise ValueError(f"{source}.prior_full_audit.path must be non-empty")
    prior_path = Path(prior_path_value)
    prior_bytes, prior_identity = stable_file_snapshot(prior_path)
    _audit_expect(
        prior.get("sha256"),
        prior_identity.get("sha256"),
        f"{source}.prior_full_audit.sha256",
    )
    prior_payload = strict_json_loads(prior_bytes, source=prior_path)
    if not isinstance(prior_payload, Mapping):
        raise ValueError(f"{prior_path}: prior P0 audit must be an object")
    _validate_pretrain_audit_envelope(
        prior_payload,
        source=prior_path,
        require_tokenizer_fingerprint=require_p0_identity,
    )
    _validate_pretrain_audit_derivations(
        prior_payload,
        source=prior_path,
        require_p0=require_p0_identity,
        allow_prior_evidence=False,
    )
    prior_scope = _audit_mapping(
        prior_payload.get("audit_scope"),
        f"{prior_path}.audit_scope",
    )
    if (
        prior_scope.get("integrity_full_scan") is not True
        or prior_scope.get("similarity_full_scan") is not True
    ):
        raise ValueError(f"{prior_path}: prior P0 primitive evidence is not a full scan")
    _audit_expect(
        prior.get("report_fingerprint"),
        prior_payload.get("report_fingerprint"),
        f"{source}.prior_full_audit.report_fingerprint",
    )
    return prior_payload, prior_path


def _split_p0_primitive_projection(
    split: Mapping[str, object],
    *,
    label: str,
) -> dict[str, object]:
    low_quality = _audit_mapping(split.get("low_quality_templates"), f"{label}.low_quality")
    reserved = _audit_mapping(split.get("reserved_token_strings"), f"{label}.reserved")
    content_safety = _audit_mapping(split.get("content_safety"), f"{label}.content_safety")
    return {
        "name": split.get("name"),
        "total_shards": split.get("total_shards"),
        "sampled_shards": split.get("sampled_shards"),
        "sampled_docs": split.get("sampled_docs"),
        "similarity_sampled_docs": split.get("similarity_sampled_docs"),
        "similarity_target_docs": split.get("similarity_target_docs"),
        "similarity_sample_complete": split.get("similarity_sample_complete"),
        "similarity_full_scan": split.get("similarity_full_scan"),
        "invalid_records": split.get("invalid_records"),
        "duplicate_doc_count": split.get("duplicate_doc_count"),
        "duplicate_prefix_count": split.get("duplicate_prefix_count"),
        "normalized_duplicate_count": split.get("normalized_duplicate_count"),
        "near_duplicate_count": split.get("near_duplicate_count"),
        "empty_docs": split.get("empty_docs"),
        "low_quality_templates": {
            "docs": low_quality.get("docs"),
            "ratio": low_quality.get("ratio"),
        },
        "reserved_token_strings": {
            "docs": reserved.get("docs"),
            "ratio": reserved.get("ratio"),
        },
        "unicode_format_controls": {
            key: value for key, value in split["unicode_format_controls"].items() if key != "examples"
        },
        "content_safety": {
            "docs": content_safety.get("docs"),
            "ratio": content_safety.get("ratio"),
            "high_risk_docs": content_safety.get("high_risk_docs"),
            "additional_pii_docs": content_safety.get("additional_pii_docs"),
            "high_risk_ratio": content_safety.get("high_risk_ratio"),
            "counts_by_category": content_safety.get("counts_by_category"),
            "counts_by_severity": content_safety.get("counts_by_severity"),
        },
        "benchmark_contamination_count": split.get("benchmark_contamination_count"),
        "benchmark_near_contamination_count": split.get(
            "benchmark_near_contamination_count"
        ),
        "quality_gate": split.get("quality_gate"),
    }


def _p0_primitive_projection(
    payload: Mapping[str, object],
    *,
    source: Path,
) -> dict[str, object]:
    train = _audit_mapping(payload.get("train"), f"{source}.train")
    val = _audit_mapping(payload.get("val"), f"{source}.val")
    leakage = _audit_mapping(payload.get("leakage"), f"{source}.leakage")
    layout = _audit_mapping(payload.get("corpus_layout"), f"{source}.corpus_layout")
    return {
        "data_fingerprint": payload.get("data_fingerprint"),
        "data_fingerprint_files": payload.get("data_fingerprint_files"),
        "benchmark_reference_count": payload.get("benchmark_reference_count"),
        "benchmark_fingerprint": payload.get("benchmark_fingerprint"),
        "benchmark_fingerprint_files": payload.get("benchmark_fingerprint_files"),
        "normalization": payload.get("normalization"),
        "near_duplicate_hamming_threshold": payload.get(
            "near_duplicate_hamming_threshold"
        ),
        "production_authenticated": layout.get("production_authenticated"),
        "audit_policy": payload.get("audit_policy"),
        "train": _split_p0_primitive_projection(train, label=f"{source}.train"),
        "val": _split_p0_primitive_projection(val, label=f"{source}.val"),
        "leakage": {
            "document_identity_semantics": leakage.get("document_identity_semantics"),
            "exact_doc_leak_count": leakage.get("exact_doc_leak_count"),
            "normalized_doc_leak_count": leakage.get("normalized_doc_leak_count"),
            "prefix_leak_count": leakage.get("prefix_leak_count"),
            "near_duplicate_leak_count": leakage.get("near_duplicate_leak_count"),
        },
        "similarity_evidence_verified": payload.get("similarity_evidence_verified"),
        "full_integrity_evidence_verified": payload.get("full_integrity_evidence_verified"),
        "full_similarity_evidence_verified": payload.get("full_similarity_evidence_verified"),
        "full_audit_evidence_verified": payload.get("full_audit_evidence_verified"),
        "normalized_leakage_checked": payload.get("normalized_leakage_checked"),
        "blocking_issue_count": payload.get("blocking_issue_count"),
        "ok": payload.get("ok"),
        "tokenizer_training_eligible": payload.get("tokenizer_training_eligible"),
        "p0_eligible": payload.get("p0_eligible"),
        "p0_errors": payload.get("p0_errors", []),
    }


def _compare_p0_replay_values(expected: object, actual: object, *, label: str) -> None:
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            raise ValueError(f"{label}: expected an object, got {type(actual).__name__}")
        if set(expected) != set(actual):
            raise ValueError(
                f"{label}: replay field set mismatch; "
                f"expected={sorted(expected)}, actual={sorted(actual)}"
            )
        for field in sorted(expected):
            _compare_p0_replay_values(
                expected[field],
                actual[field],
                label=f"{label}.{field}",
            )
        return
    _audit_expect(actual, expected, label)


def _replay_p0_audit_primitives(
    payload: Mapping[str, object],
    *,
    source: Path,
    require_p0_identity: bool,
) -> None:
    """Replay full-corpus P0 blockers from Parquet bytes and compare evidence."""
    _validate_audit_policy(payload, source=source, required=True)
    _validated_benchmark_replay_paths(payload, source=source)
    evidence, evidence_source = _load_full_p0_audit_evidence(
        payload,
        source=source,
        require_p0_identity=require_p0_identity,
    )
    policy = _validate_audit_policy(evidence, source=evidence_source, required=True)
    assert policy is not None
    benchmark_paths = _validated_benchmark_replay_paths(
        evidence,
        source=evidence_source,
    )

    # Keep the scanner implementation single-sourced with report generation.
    # Import lazily so non-P0 metadata consumers do not pay the PyArrow cost.
    from tasks.base.pretrain_data_audit import build_audit_report

    replay = build_audit_report(
        data_dir=str(payload["data_dir"]),
        max_train_shards=0,
        max_row_groups_per_shard=0,
        max_docs_per_split=0,
        max_chars_per_doc=int(policy["max_chars_per_doc"]),
        prefix_chars=int(policy["prefix_chars"]),
        tokenizer=None,
        tokenizer_fingerprint_value=(
            str(payload["tokenizer_fingerprint"])
            if is_sha256_fingerprint(payload.get("tokenizer_fingerprint"))
            else None
        ),
        benchmark_files=benchmark_paths,
        near_duplicate_hamming=int(policy["near_duplicate_hamming"]),
        allow_partial_corpus=False,
        max_audit_memory_bytes=int(policy["max_audit_memory_bytes"]),
        max_similarity_docs_per_split=0,
        row_batch_size=int(policy["row_batch_size"]),
    )
    replay["p0_eligible"] = bool(
        replay.get("tokenizer_training_eligible")
        and is_sha256_fingerprint(payload.get("tokenizer_fingerprint"))
    )
    replay["p0_errors"] = []
    expected_projection = _p0_primitive_projection(evidence, source=evidence_source)
    actual_projection = _p0_primitive_projection(replay, source=source)
    _compare_p0_replay_values(
        expected_projection,
        actual_projection,
        label=f"{source}.p0_primitive_replay",
    )


def _validate_split_quality(
    split: Mapping[str, object],
    *,
    label: str,
) -> int:
    sampled_docs = _audit_nonnegative_int(
        split.get("sampled_docs"),
        f"{label}.sampled_docs",
    )
    invalid_records = _audit_nonnegative_int(
        split.get("invalid_records"),
        f"{label}.invalid_records",
    )
    exact_duplicates = _audit_nonnegative_int(
        split.get("duplicate_doc_count"),
        f"{label}.duplicate_doc_count",
    )
    normalized_duplicates = _audit_nonnegative_int(
        split.get("normalized_duplicate_count"),
        f"{label}.normalized_duplicate_count",
    )
    empty_docs = _audit_nonnegative_int(
        split.get("empty_docs"),
        f"{label}.empty_docs",
    )
    low_quality = _audit_mapping(
        split.get("low_quality_templates"),
        f"{label}.low_quality_templates",
    )
    low_quality_docs = _audit_nonnegative_int(
        low_quality.get("docs"),
        f"{label}.low_quality_templates.docs",
    )
    reserved = _audit_mapping(
        split.get("reserved_token_strings"),
        f"{label}.reserved_token_strings",
    )
    reserved_docs = _audit_nonnegative_int(
        reserved.get("docs"),
        f"{label}.reserved_token_strings.docs",
    )
    content_safety = _audit_mapping(
        split.get("content_safety"),
        f"{label}.content_safety",
    )
    content_safety_docs = _audit_nonnegative_int(
        content_safety.get("docs"),
        f"{label}.content_safety.docs",
    )
    high_risk_docs = _audit_nonnegative_int(
        content_safety.get("high_risk_docs"),
        f"{label}.content_safety.high_risk_docs",
    )
    additional_pii_docs = _audit_nonnegative_int(
        content_safety.get("additional_pii_docs"),
        f"{label}.content_safety.additional_pii_docs",
    )
    if high_risk_docs + additional_pii_docs > content_safety_docs:
        raise ValueError(f"{label}.content_safety blocking documents exceed content_safety.docs")

    unicode = _audit_mapping(split.get("unicode_format_controls"), f"{label}.unicode_format_controls")
    unicode_docs = _audit_nonnegative_int(unicode.get("documents"), f"{label}.unicode documents")
    unicode_blocked_docs = _audit_nonnegative_int(
        unicode.get("blocked_documents"), f"{label}.unicode blocked documents",
    )
    unicode_total = _audit_nonnegative_int(unicode.get("total_findings"), f"{label}.unicode findings")
    unicode_counts = _audit_mapping(unicode.get("counts_by_codepoint"), f"{label}.unicode counts")
    if not unicode_blocked_docs <= unicode_docs <= min(sampled_docs, unicode_total):
        raise ValueError(f"{label}: inconsistent Unicode document counts")
    _audit_expect(
        sum(_audit_nonnegative_int(count, f"{label}.unicode {code}") for code, count in unicode_counts.items()),
        unicode_total,
        f"{label}.unicode total findings",
    )

    duplicate_docs = exact_duplicates + normalized_duplicates
    duplicate_ratio = duplicate_docs / sampled_docs if sampled_docs else 0.0
    low_quality_ratio = low_quality_docs / sampled_docs if sampled_docs else 0.0
    duplicate_blocked = duplicate_docs > 0 and duplicate_ratio >= MAX_WITHIN_SPLIT_DUPLICATE_RATIO
    low_quality_blocked = (
        low_quality_docs > 0 and low_quality_ratio >= MAX_LOW_QUALITY_TEMPLATE_RATIO
    )
    blocking_issue_count = (
        empty_docs
        + reserved_docs
        + high_risk_docs
        + additional_pii_docs
        + unicode_blocked_docs
        + (duplicate_docs if duplicate_blocked else 0)
        + (low_quality_docs if low_quality_blocked else 0)
    )

    gate = _audit_mapping(split.get("quality_gate"), f"{label}.quality_gate")
    expected_values = {
        "ok": blocking_issue_count == 0,
        "blocking_issue_count": blocking_issue_count,
        "empty_docs_blocked": empty_docs > 0,
        "within_split_duplicates": duplicate_docs,
        "within_split_exact_duplicates": exact_duplicates,
        "within_split_normalized_only_duplicates": normalized_duplicates,
        "within_split_duplicate_sampled_docs": sampled_docs,
        "within_split_duplicates_blocked": duplicate_blocked,
        "low_quality_template_docs": low_quality_docs,
        "low_quality_templates_blocked": low_quality_blocked,
        "reserved_token_string_docs": reserved_docs,
        "reserved_token_strings_blocked": reserved_docs > 0,
        "unicode_format_control_blocked_docs": unicode_blocked_docs,
        "content_safety_docs": content_safety_docs,
        "content_safety_high_risk_docs": high_risk_docs,
        "content_safety_additional_pii_docs": additional_pii_docs,
        "content_safety_high_risk_blocked": high_risk_docs > 0,
    }
    for field, expected in expected_values.items():
        _audit_expect(gate.get(field), expected, f"{label}.quality_gate.{field}")
    _audit_expect(
        gate.get("within_split_duplicate_identity_semantics"),
        "exact_or_normalized_only_disjoint_document_union",
        f"{label}.quality_gate.within_split_duplicate_identity_semantics",
    )
    _audit_ratio(
        gate.get("within_split_duplicate_ratio"),
        duplicate_ratio,
        f"{label}.quality_gate.within_split_duplicate_ratio",
    )
    _audit_ratio(
        gate.get("within_split_duplicate_ratio_limit"),
        MAX_WITHIN_SPLIT_DUPLICATE_RATIO,
        f"{label}.quality_gate.within_split_duplicate_ratio_limit",
    )
    _audit_ratio(
        gate.get("low_quality_template_ratio"),
        low_quality_ratio,
        f"{label}.quality_gate.low_quality_template_ratio",
    )
    _audit_ratio(
        gate.get("low_quality_template_ratio_limit"),
        MAX_LOW_QUALITY_TEMPLATE_RATIO,
        f"{label}.quality_gate.low_quality_template_ratio_limit",
    )
    _audit_nonnegative_int(
        split.get("benchmark_contamination_count"),
        f"{label}.benchmark_contamination_count",
    )
    _audit_nonnegative_int(
        split.get("benchmark_near_contamination_count"),
        f"{label}.benchmark_near_contamination_count",
    )
    return invalid_records + blocking_issue_count


def _validate_similarity_sampling(
    split: Mapping[str, object],
    *,
    max_similarity_docs: int,
    label: str,
) -> tuple[int, bool, bool]:
    """Recompute similarity coverage from counters instead of report booleans."""
    sampled_docs = _audit_nonnegative_int(
        split.get("sampled_docs"),
        f"{label}.sampled_docs",
    )
    similarity_sampled_docs = _audit_nonnegative_int(
        split.get("similarity_sampled_docs"),
        f"{label}.similarity_sampled_docs",
    )
    similarity_target_docs = _audit_nonnegative_int(
        split.get("similarity_target_docs"),
        f"{label}.similarity_target_docs",
    )
    if similarity_sampled_docs > sampled_docs:
        raise ValueError(f"{label}.similarity_sampled_docs exceeds sampled_docs")
    expected_target_docs = (
        sampled_docs if max_similarity_docs <= 0 else min(sampled_docs, max_similarity_docs)
    )
    _audit_expect(
        similarity_target_docs,
        expected_target_docs,
        f"{label}.similarity_target_docs",
    )
    sample_complete = similarity_sampled_docs == expected_target_docs
    full_scan = similarity_sampled_docs == sampled_docs
    _audit_expect(
        split.get("similarity_sample_complete"),
        sample_complete,
        f"{label}.similarity_sample_complete",
    )
    _audit_expect(
        split.get("similarity_full_scan"),
        full_scan,
        f"{label}.similarity_full_scan",
    )
    return sampled_docs, sample_complete, full_scan


def _validate_pretrain_audit_envelope(
    payload: Mapping[str, object],
    *,
    source: Path,
    require_tokenizer_fingerprint: bool,
) -> None:
    if payload.get("schema") != PRETRAIN_AUDIT_SCHEMA:
        raise ValueError(
            f"{source}.schema: expected {PRETRAIN_AUDIT_SCHEMA!r}, got {payload.get('schema')!r}"
        )
    validate_report_fingerprint(dict(payload))
    if payload.get("ok") is not True or payload.get("blocking_issue_count") != 0:
        raise ValueError(
            f"{source}: data audit has blocking issues "
            f"(ok={payload.get('ok')!r}, "
            f"blocking_issue_count={payload.get('blocking_issue_count')!r})"
        )
    _sha256_prefixed(
        payload.get("data_fingerprint"),
        f"{source}.data_fingerprint",
    )
    tokenizer_identity = payload.get("tokenizer_fingerprint")
    if tokenizer_identity is not None:
        _sha256_prefixed(
            tokenizer_identity,
            f"{source}.tokenizer_fingerprint",
        )
    elif require_tokenizer_fingerprint:
        raise ValueError(f"{source}.tokenizer_fingerprint is required")
    if payload.get("data_fingerprint_algorithm") != ("sha256-relative-path-split-content-v2"):
        raise ValueError(
            f"{source}.data_fingerprint_algorithm: expected "
            "'sha256-relative-path-split-content-v2', "
            f"got {payload.get('data_fingerprint_algorithm')!r}"
        )
    fingerprint_files = payload.get("data_fingerprint_files")
    if not isinstance(fingerprint_files, list) or not fingerprint_files:
        raise ValueError(f"{source}: data_fingerprint_files must be a non-empty list")
    fingerprint_file_count = _audit_nonnegative_int(
        payload.get("data_fingerprint_file_count"),
        f"{source}.data_fingerprint_file_count",
    )
    if fingerprint_file_count != len(fingerprint_files):
        raise ValueError(f"{source}: data_fingerprint_file_count mismatch")
    entries_fingerprint = content_file_set_fingerprint_from_entries(fingerprint_files)
    if entries_fingerprint != payload["data_fingerprint"]:
        raise ValueError(f"{source}: data_fingerprint_files do not reproduce data_fingerprint")
    data_dir = payload.get("data_dir")
    if not isinstance(data_dir, str) or not data_dir:
        raise ValueError(f"{source}: data_dir must be a non-empty path string")


def _validate_pretrain_audit_derivations(
    payload: Mapping[str, object],
    *,
    source: Path,
    require_p0: bool,
    allow_prior_evidence: bool = True,
) -> None:
    _validate_audit_policy(payload, source=source, required=True)
    layout = _audit_mapping(payload.get("corpus_layout"), f"{source}.corpus_layout")
    custom_manifest = layout.get("custom_manifest")
    authenticated_custom = isinstance(custom_manifest, Mapping)
    data_dir = payload.get("data_dir")
    assert isinstance(data_dir, str)
    split_paths = load_parquet_split_paths(data_dir)
    declared_splits = {
        Path(path).name: split for split, paths in split_paths.items() for path in paths
    }
    audited_splits = {
        entry["relative_path"]: entry["split"] for entry in payload["data_fingerprint_files"]
    }
    if declared_splits != audited_splits:
        raise ValueError(f"{source}: declared train/val paths differ from audit evidence")
    actual_custom_manifest = validate_pretrain_text_parquet_manifest(data_dir)
    if authenticated_custom:
        if actual_custom_manifest is None:
            raise ValueError(f"{source}: audited custom corpus manifest no longer exists")
        _audit_expect(
            dict(custom_manifest),
            actual_custom_manifest,
            f"{source}.corpus_layout.custom_manifest",
        )
    elif actual_custom_manifest is not None:
        raise ValueError(f"{source}: live corpus has a manifest absent from audit evidence")
    manifest_attested = bool(
        actual_custom_manifest is not None
        and custom_manifest.get("schema") == "nanochat.pretrain_text_parquet.v1"
        and custom_manifest.get("reserved_token_strings_removed") is True
        and custom_manifest.get("reserved_token_strings_contract") == "manifest_attested"
        and isinstance(custom_manifest.get("manifest_path"), str)
        and bool(custom_manifest.get("manifest_path"))
        and is_sha256_fingerprint(custom_manifest.get("manifest_sha256"))
        and is_sha256_fingerprint(custom_manifest.get("report_fingerprint"))
        and custom_manifest.get("data_fingerprint") == payload.get("data_fingerprint")
        and custom_manifest.get("shard_count") == payload.get("data_fingerprint_file_count")
    )
    _audit_expect(
        layout.get("authenticated_custom"),
        authenticated_custom,
        f"{source}.corpus_layout.authenticated_custom",
    )
    _audit_expect(
        layout.get("production_authenticated"),
        manifest_attested,
        f"{source}.corpus_layout.production_authenticated",
    )
    if authenticated_custom:
        _audit_expect(
            layout.get("kind"),
            "authenticated_custom",
            f"{source}.corpus_layout.kind",
        )
    allow_partial = _audit_bool(
        layout.get("allow_partial_corpus"),
        f"{source}.corpus_layout.allow_partial_corpus",
    )

    benchmark_count = _audit_nonnegative_int(
        payload.get("benchmark_reference_count"),
        f"{source}.benchmark_reference_count",
    )
    benchmark_checked = benchmark_count > 0
    _audit_expect(
        payload.get("benchmark_contamination_checked"),
        benchmark_checked,
        f"{source}.benchmark_contamination_checked",
    )
    benchmark_entries = payload.get("benchmark_fingerprint_files")
    if not isinstance(benchmark_entries, list):
        raise ValueError(f"{source}.benchmark_fingerprint_files must be a list")
    if benchmark_entries:
        if payload.get("benchmark_fingerprint_algorithm") != ("sha256-relative-path-content-v1"):
            raise ValueError(f"{source}.benchmark_fingerprint_algorithm is unsupported")
        benchmark_fingerprint = benchmark_file_set_fingerprint_from_entries(benchmark_entries)
        _audit_expect(
            payload.get("benchmark_fingerprint"),
            benchmark_fingerprint,
            f"{source}.benchmark_fingerprint",
        )
    else:
        _audit_expect(
            payload.get("benchmark_fingerprint"),
            None,
            f"{source}.benchmark_fingerprint",
        )
    if benchmark_checked and not benchmark_entries:
        raise ValueError(
            f"{source}: benchmark_reference_count is positive but no benchmark "
            "fingerprint entries are present"
        )

    scope = _audit_mapping(payload.get("audit_scope"), f"{source}.audit_scope")
    declared_integrity_full_scan = _audit_bool(
        scope.get("integrity_full_scan"),
        f"{source}.audit_scope.integrity_full_scan",
    )
    max_train_shards = _audit_int(
        scope.get("max_train_shards"),
        f"{source}.audit_scope.max_train_shards",
    )
    max_row_groups = _audit_int(
        scope.get("max_row_groups_per_shard"),
        f"{source}.audit_scope.max_row_groups_per_shard",
    )
    max_docs = _audit_int(
        scope.get("max_docs_per_split"),
        f"{source}.audit_scope.max_docs_per_split",
    )
    max_similarity_docs = _audit_nonnegative_int(
        scope.get("max_similarity_docs_per_split"),
        f"{source}.audit_scope.max_similarity_docs_per_split",
    )
    row_batch_size = _audit_nonnegative_int(
        scope.get("row_batch_size"),
        f"{source}.audit_scope.row_batch_size",
    )
    if row_batch_size < 1:
        raise ValueError(f"{source}.audit_scope.row_batch_size must be positive")
    integrity_full_scan = bool(max_train_shards <= 0 and max_row_groups <= 0 and max_docs <= 0)
    _audit_expect(
        declared_integrity_full_scan,
        integrity_full_scan,
        f"{source}.audit_scope.integrity_full_scan",
    )
    _audit_expect(
        scope.get("exact_and_normalized_full_scan"),
        integrity_full_scan,
        f"{source}.audit_scope.exact_and_normalized_full_scan",
    )
    train = _audit_mapping(payload.get("train"), f"{source}.train")
    val = _audit_mapping(payload.get("val"), f"{source}.val")
    (
        train_sampled_docs,
        train_similarity_complete,
        train_similarity_full_scan,
    ) = _validate_similarity_sampling(
        train,
        max_similarity_docs=max_similarity_docs,
        label=f"{source}.train",
    )
    (
        val_sampled_docs,
        val_similarity_complete,
        val_similarity_full_scan,
    ) = _validate_similarity_sampling(
        val,
        max_similarity_docs=max_similarity_docs,
        label=f"{source}.val",
    )
    similarity_covers_integrity_scope = bool(
        train_similarity_full_scan and val_similarity_full_scan
    )
    _audit_expect(
        scope.get("similarity_covers_integrity_scope"),
        similarity_covers_integrity_scope,
        f"{source}.audit_scope.similarity_covers_integrity_scope",
    )
    similarity_full_scan = bool(integrity_full_scan and similarity_covers_integrity_scope)
    _audit_expect(
        scope.get("similarity_full_scan"),
        similarity_full_scan,
        f"{source}.audit_scope.similarity_full_scan",
    )
    _audit_expect(
        payload.get("normalized_leakage_full_scan"),
        integrity_full_scan,
        f"{source}.normalized_leakage_full_scan",
    )
    _audit_expect(
        payload.get("duplicate_and_leakage_scope"),
        "full_corpus" if integrity_full_scan else "integrity_sample",
        f"{source}.duplicate_and_leakage_scope",
    )
    _audit_expect(
        payload.get("near_duplicate_scope"),
        ("full_corpus" if similarity_full_scan else "deterministic_similarity_sample"),
        f"{source}.near_duplicate_scope",
    )
    _audit_expect(
        payload.get("exact_benchmark_contamination_scope"),
        "integrity_scan",
        f"{source}.exact_benchmark_contamination_scope",
    )
    _audit_expect(
        payload.get("near_benchmark_contamination_scope"),
        ("integrity_scan" if similarity_full_scan else "deterministic_similarity_sample"),
        f"{source}.near_benchmark_contamination_scope",
    )

    split_blocking = _validate_split_quality(
        train, label=f"{source}.train"
    ) + _validate_split_quality(val, label=f"{source}.val")
    similarity_evidence_verified = bool(
        train_sampled_docs > 0
        and val_sampled_docs > 0
        and train_similarity_complete
        and val_similarity_complete
    )
    _audit_expect(
        payload.get("similarity_evidence_verified"),
        similarity_evidence_verified,
        f"{source}.similarity_evidence_verified",
    )

    leakage = _audit_mapping(payload.get("leakage"), f"{source}.leakage")
    _audit_expect(
        leakage.get("document_identity_semantics"),
        "exact_or_normalized_only_disjoint_document_union",
        f"{source}.leakage.document_identity_semantics",
    )
    exact_leaks = _audit_nonnegative_int(
        leakage.get("exact_doc_leak_count"),
        f"{source}.leakage.exact_doc_leak_count",
    )
    normalized_leaks = _audit_nonnegative_int(
        leakage.get("normalized_doc_leak_count"),
        f"{source}.leakage.normalized_doc_leak_count",
    )
    near_leaks = _audit_nonnegative_int(
        leakage.get("near_duplicate_leak_count"),
        f"{source}.leakage.near_duplicate_leak_count",
    )

    benchmark_blocking = sum(
        _audit_nonnegative_int(
            split.get(field),
            f"{source}.{name}.{field}",
        )
        for name, split in (("train", train), ("val", val))
        for field in (
            "benchmark_contamination_count",
            "benchmark_near_contamination_count",
        )
    )
    base_blocking_issue_count = (
        split_blocking
        + exact_leaks
        + normalized_leaks
        + near_leaks
        + benchmark_blocking
        + int(train_sampled_docs == 0)
        + int(val_sampled_docs == 0)
        + int(train_sampled_docs > 0 and not train_similarity_complete)
        + int(val_sampled_docs > 0 and not val_similarity_complete)
        + int(not manifest_attested and not allow_partial)
    )
    p0_errors = payload.get("p0_errors", [])
    if not isinstance(p0_errors, list) or not all(
        isinstance(error, str) and error for error in p0_errors
    ):
        raise ValueError(f"{source}.p0_errors must be a list of non-empty strings")
    derived_blocking_issue_count = base_blocking_issue_count + len(p0_errors)
    _audit_expect(
        payload.get("blocking_issue_count"),
        derived_blocking_issue_count,
        f"{source}.blocking_issue_count",
    )
    derived_ok = derived_blocking_issue_count == 0
    _audit_expect(payload.get("ok"), derived_ok, f"{source}.ok")

    prior = payload.get("prior_full_audit")
    prior_full_evidence = False
    if prior is not None:
        if not allow_prior_evidence:
            raise ValueError(f"{source}: nested prior_full_audit evidence is not allowed")
        prior = _audit_mapping(prior, f"{source}.prior_full_audit")
        prior_path = prior.get("path")
        if not isinstance(prior_path, str) or not prior_path:
            raise ValueError(f"{source}.prior_full_audit.path must be a path string")
        for field in ("sha256", "report_fingerprint", "data_fingerprint"):
            _sha256_prefixed(
                prior.get(field),
                f"{source}.prior_full_audit.{field}",
            )
        prior_benchmark = prior.get("benchmark_fingerprint")
        if not is_sha256_fingerprint(prior_benchmark):
            raise ValueError(
                f"{source}.prior_full_audit.benchmark_fingerprint must be a "
                "sha256: content fingerprint"
            )
        _audit_expect(
            prior.get("data_fingerprint"),
            payload.get("data_fingerprint"),
            f"{source}.prior_full_audit.data_fingerprint",
        )
        _audit_expect(
            prior_benchmark,
            payload.get("benchmark_fingerprint"),
            f"{source}.prior_full_audit.benchmark_fingerprint",
        )
        prior_bytes, prior_identity = stable_file_snapshot(prior_path)
        prior_payload = strict_json_loads(prior_bytes, source=prior_path)
        prior_payload = _audit_mapping(
            prior_payload,
            f"{source}.prior_full_audit artifact",
        )
        prior_source = Path(prior_path)
        _validate_pretrain_audit_envelope(
            prior_payload,
            source=prior_source,
            require_tokenizer_fingerprint=True,
        )
        _validate_pretrain_audit_derivations(
            prior_payload,
            source=prior_source,
            require_p0=True,
            allow_prior_evidence=False,
        )
        prior_scope = _audit_mapping(
            prior_payload.get("audit_scope"),
            f"{prior_source}.audit_scope",
        )
        if (
            prior_scope.get("integrity_full_scan") is not True
            or prior_scope.get("similarity_full_scan") is not True
        ):
            raise ValueError(
                f"{prior_source}: prior audit must contain current full-corpus "
                "integrity and similarity evidence"
            )
        _audit_expect(
            prior.get("sha256"),
            prior_identity["sha256"],
            f"{source}.prior_full_audit.sha256",
        )
        _audit_expect(
            prior.get("report_fingerprint"),
            prior_payload.get("report_fingerprint"),
            f"{source}.prior_full_audit.report_fingerprint",
        )
        _audit_expect(
            prior.get("data_fingerprint"),
            prior_payload.get("data_fingerprint"),
            f"{source}.prior_full_audit.data_fingerprint",
        )
        _audit_expect(
            prior_benchmark,
            prior_payload.get("benchmark_fingerprint"),
            f"{source}.prior_full_audit.benchmark_fingerprint",
        )
        prior_full_evidence = True

    full_integrity_evidence = bool(integrity_full_scan or prior_full_evidence)
    full_similarity_evidence = bool(similarity_full_scan or prior_full_evidence)
    _audit_expect(
        payload.get("full_integrity_evidence_verified"),
        full_integrity_evidence,
        f"{source}.full_integrity_evidence_verified",
    )
    _audit_expect(
        payload.get("full_similarity_evidence_verified"),
        full_similarity_evidence,
        f"{source}.full_similarity_evidence_verified",
    )
    full_audit_evidence = bool(
        full_integrity_evidence and full_similarity_evidence and similarity_evidence_verified
    )
    _audit_expect(
        payload.get("full_audit_evidence_verified"),
        full_audit_evidence,
        f"{source}.full_audit_evidence_verified",
    )
    near_duplicate_hamming = _audit_nonnegative_int(
        payload.get("near_duplicate_hamming_threshold"),
        f"{source}.near_duplicate_hamming_threshold",
    )
    if near_duplicate_hamming >= 16:
        raise ValueError(f"{source}.near_duplicate_hamming_threshold must be < 16")
    tokenizer_training_eligible = bool(
        derived_ok
        and full_integrity_evidence
        and full_similarity_evidence
        and similarity_evidence_verified
        and near_duplicate_hamming >= FORMAL_MIN_NEAR_DUPLICATE_HAMMING
        and benchmark_checked
        and payload.get("benchmark_fingerprint")
        and payload.get("normalized_leakage_checked") is True
        and manifest_attested
    )
    _audit_expect(
        payload.get("tokenizer_training_eligible"),
        tokenizer_training_eligible,
        f"{source}.tokenizer_training_eligible",
    )
    p0_eligible = bool(
        tokenizer_training_eligible and is_sha256_fingerprint(payload.get("tokenizer_fingerprint"))
    )
    _audit_expect(
        payload.get("p0_eligible"),
        p0_eligible,
        f"{source}.p0_eligible",
    )
    if require_p0 and (
        not p0_eligible
        or allow_partial
        or not manifest_attested
        or exact_leaks
        or normalized_leaks
        or near_leaks
        or benchmark_blocking
    ):
        raise ValueError(f"{source}: audit evidence does not satisfy P0")


def load_verified_data_audit_snapshot(
    path: str | Path,
    *,
    require_p0: bool = True,
    require_primitive_replay: bool = False,
) -> tuple[dict, dict[str, object]]:
    """Validate one report snapshot and replay bytes behind eligibility claims.

    Formal P0 reports and tokenizer-training/full-audit claims are not trusted
    solely because their JSON derivations and self-fingerprint are consistent.
    Their blocker primitives are recomputed from the bound Parquet corpus.
    """
    source = Path(path)
    payload_bytes, identity = stable_file_snapshot(source)
    payload = strict_json_loads(payload_bytes, source=source)
    if not isinstance(payload, dict):
        raise ValueError(f"{source}: data audit must be a JSON object")
    _validate_pretrain_audit_envelope(
        payload,
        source=source,
        require_tokenizer_fingerprint=require_p0,
    )
    _validate_pretrain_audit_derivations(
        payload,
        source=source,
        require_p0=require_p0,
    )
    if require_p0:
        if not payload.get("tokenizer_training_eligible"):
            raise ValueError(f"{source}: audit is not tokenizer-training eligible")
        if not payload.get("p0_eligible"):
            raise ValueError(f"{source}: audit is not P0 eligible")
        if not payload.get("full_audit_evidence_verified"):
            raise ValueError(f"{source}: missing current/prior full-scan evidence")
        if (
            not payload.get("benchmark_contamination_checked")
            or payload.get("benchmark_reference_count", 0) < 1
        ):
            raise ValueError(f"{source}: benchmark contamination was not checked")
    claims_training_eligibility = bool(
        payload.get("tokenizer_training_eligible") is True
        and payload.get("full_audit_evidence_verified") is True
    )
    if require_primitive_replay:
        if payload.get("tokenizer_training_eligible") is not True:
            raise ValueError(f"{source}: primitive replay requires tokenizer-training eligibility")
        if payload.get("full_audit_evidence_verified") is not True:
            raise ValueError(f"{source}: primitive replay requires full-audit evidence")
    if require_p0 or require_primitive_replay or claims_training_eligibility:
        _replay_p0_audit_primitives(
            payload,
            source=source,
            require_p0_identity=bool(require_p0 or payload.get("p0_eligible") is True),
        )
    return payload, identity


def load_verified_data_audit(
    path: str | Path,
    *,
    require_p0: bool = True,
    require_primitive_replay: bool = False,
) -> dict:
    payload, _identity = load_verified_data_audit_snapshot(
        path,
        require_p0=require_p0,
        require_primitive_replay=require_primitive_replay,
    )
    return payload


def _checkpoint_train_tokens(meta: Mapping[str, object], source: Path) -> int:
    loop_state = meta.get("loop_state")
    if not isinstance(loop_state, Mapping):
        raise ValueError(f"{source}: checkpoint has no loop_state")
    value = loop_state.get("total_training_tokens_seen")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{source}: loop_state.total_training_tokens_seen must be positive")
    return value


def _checkpoint_seed(meta: Mapping[str, object], source: Path) -> int:
    user_config = meta.get("user_config")
    if not isinstance(user_config, Mapping):
        raise ValueError(f"{source}: checkpoint has no user_config")
    seed = user_config.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"{source}: checkpoint user_config.seed must be a non-negative integer")
    return seed


def validate_inference_parameters(parameters: Mapping[str, object]) -> dict:
    required = (
        "temperature",
        "top_k",
        "top_p",
        "max_new_tokens",
        "num_samples",
        "batch_size",
        "concurrency",
        "max_problems",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "stop_condition",
        "include_terminal_tokens",
        "seed",
    )
    missing = [name for name in required if name not in parameters]
    if missing:
        raise ValueError("inference parameters missing: " + ", ".join(missing))
    result = dict(parameters)
    temperature = result["temperature"]
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or temperature < 0
    ):
        raise ValueError("inference temperature must be finite and non-negative")
    top_p = result["top_p"]
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(float(top_p))
        or not 0.0 < float(top_p) <= 1.0
    ):
        raise ValueError("inference top_p must be finite and in (0, 1]")
    repetition_penalty = result["repetition_penalty"]
    if (
        isinstance(repetition_penalty, bool)
        or not isinstance(repetition_penalty, (int, float))
        or not math.isfinite(float(repetition_penalty))
        or float(repetition_penalty) <= 0.0
    ):
        raise ValueError("inference repetition_penalty must be positive and finite")
    for name in ("presence_penalty", "frequency_penalty"):
        value = result[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"inference {name} must be finite")
    for name in ("top_k", "max_new_tokens", "num_samples", "batch_size", "concurrency", "seed"):
        value = result[name]
        minimum = 0 if name in {"top_k", "seed"} else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"inference {name} must be an integer >= {minimum}")
    if result["num_samples"] != 1:
        raise ValueError("formal P0 inference requires num_samples=1")
    if result["max_problems"] is not None:
        raise ValueError("formal P0 inference requires max_problems=null (full suite)")
    if result["stop_condition"] != "tokenizer_stop_tokens_or_max_new_tokens":
        raise ValueError("unsupported formal P0 stop_condition")
    if result["include_terminal_tokens"] is not False:
        raise ValueError("formal P0 evaluation must not include terminal tokens in completions")
    return result


def _checkpoint_reference_from_path(meta: Mapping[str, object], meta_path: Path) -> dict:
    if meta.get("checkpoint_format") == DISTRIBUTED_CHECKPOINT_FORMAT:
        checkpoint_dir = meta_path.parent.parent
    else:
        checkpoint_dir = meta_path.parent
    family_names = {
        "base_checkpoints": "base",
        "mid_checkpoints": "mid",
        "chatsft_checkpoints": "sft",
        "chatdpo_checkpoints": "dpo",
        "chatrl_checkpoints": "rl",
    }
    source = family_names.get(checkpoint_dir.parent.name)
    if source is None:
        raise ValueError(f"{meta_path}: checkpoint directory is outside a recognized model family")
    reference = normalize_parent_checkpoint(
        {
            "source": source,
            "model_tag": checkpoint_dir.name,
            "step": meta.get("step"),
            CHECKPOINT_SHA256_KEY: meta.get(CHECKPOINT_SHA256_KEY),
        },
        source=f"{meta_path} resolved checkpoint",
    )
    if reference is None:
        raise ValueError(f"{meta_path}: resolved checkpoint identity is missing")
    return reference


def _contains_inference_parameters(value: object, expected: Mapping[str, object]) -> bool:
    if isinstance(value, Mapping):
        if all(value.get(key) == expected_value for key, expected_value in expected.items()):
            return True
        return any(_contains_inference_parameters(child, expected) for child in value.values())
    if isinstance(value, list):
        return any(_contains_inference_parameters(child, expected) for child in value)
    return False


def build_run_contract(
    checkpoint_meta_path: str | Path,
    data_audit_path: str | Path,
    tokenizer_dir: str | Path,
    p0_manifest_path: str | Path,
    inference_parameters: Mapping[str, object],
    *,
    report_path: str | Path,
    expected_training_seed: int | None = None,
) -> dict:
    meta, checkpoint_path, checkpoint_identity = _load_object(
        checkpoint_meta_path,
        "checkpoint metadata",
    )
    if not isinstance(meta.get("model_config"), dict):
        raise ValueError(f"{checkpoint_path}: checkpoint has no model_config")
    meta = _bind_checkpoint_metadata_to_weights(meta, checkpoint_path)
    model_config = dict(meta["model_config"])
    conversion_method = meta.get("conversion_method")
    if conversion_method != "pretrain_from_scratch" and not (
        isinstance(conversion_method, str) and conversion_method.startswith("resume_training")
    ):
        raise ValueError(
            f"{checkpoint_path}: P0 architecture run contract requires a BASE pretraining checkpoint, "
            f"got conversion_method={conversion_method!r}"
        )
    training_seed = _checkpoint_seed(meta, checkpoint_path)
    if expected_training_seed is not None and training_seed != expected_training_seed:
        raise ValueError(
            f"checkpoint training seed {training_seed} does not match expected "
            f"training seed {expected_training_seed}"
        )
    train_tokens = _checkpoint_train_tokens(meta, checkpoint_path)
    require_unchanged_file_snapshot(checkpoint_path, checkpoint_identity)

    audit, audit_identity = load_verified_data_audit_snapshot(
        data_audit_path,
        require_p0=True,
    )
    audit_file_sha256 = audit_identity["sha256"]
    checkpoint_audit = meta.get("data_audit")
    if (
        not isinstance(checkpoint_audit, Mapping)
        or checkpoint_audit.get("sha256") != audit_file_sha256
    ):
        raise ValueError(
            "checkpoint is not bound to the selected data-audit artifact: "
            f"checkpoint={checkpoint_audit!r}, audit={audit_file_sha256}"
        )
    runtime_tokenizer_fingerprint = "sha256:" + tokenizer_fingerprint(tokenizer_dir)
    if audit["tokenizer_fingerprint"] != runtime_tokenizer_fingerprint:
        raise ValueError("data audit tokenizer fingerprint differs from the selected tokenizer")
    for field in ("data_fingerprint", "tokenizer_fingerprint"):
        if meta.get(field) != audit[field]:
            raise ValueError(
                f"checkpoint {field} is not bound to the audited input: "
                f"checkpoint={meta.get(field)!r}, audit={audit[field]!r}"
            )

    manifest_before, manifest_path, manifest_identity = _load_object(
        p0_manifest_path,
        "P0 manifest",
    )
    manifest = verify_manifest(p0_manifest_path, require_p0_coverage=True)
    manifest_after, _manifest_path, manifest_identity_after = _load_object(
        p0_manifest_path,
        "P0 manifest",
    )
    if manifest_after != manifest_before or manifest_identity_after != manifest_identity:
        raise RuntimeError("P0 manifest changed while it was being verified")
    parameters = validate_inference_parameters(inference_parameters)
    evaluation_seed = parameters["seed"]
    report_attestation = create_report_attestation(report_path)
    expected_checkpoint = _checkpoint_reference_from_path(meta, checkpoint_path)
    if report_attestation["resolved_checkpoint"] != expected_checkpoint:
        raise ValueError(
            "evaluation report resolved checkpoint differs from checkpoint metadata: "
            f"report={report_attestation['resolved_checkpoint']!r}, "
            f"checkpoint={expected_checkpoint!r}"
        )
    if report_attestation["seed"] != evaluation_seed:
        raise ValueError(
            f"evaluation report seed {report_attestation['seed']} differs from "
            f"inference evaluation seed {evaluation_seed}"
        )
    if report_attestation["eval_suite_fingerprint"] != manifest["eval_suite_fingerprint"]:
        raise ValueError(
            "evaluation report suite fingerprint differs from the selected P0 manifest"
        )
    if not _contains_inference_parameters(
        report_attestation["inference_config"],
        parameters,
    ):
        raise ValueError(
            "evaluation report inference_config does not contain the run-contract parameters"
        )
    return {
        "schema": RUN_CONTRACT_SCHEMA,
        "training_seed": training_seed,
        "evaluation_seed": evaluation_seed,
        "resolved_checkpoint": expected_checkpoint,
        "data_fingerprint": audit["data_fingerprint"],
        "tokenizer_fingerprint": runtime_tokenizer_fingerprint,
        "train_tokens": train_tokens,
        "eval_suite_fingerprint": manifest["eval_suite_fingerprint"],
        "inference_parameters": parameters,
        "model_config": model_config,
        "checkpoint_step": meta.get("step"),
        "report_attestation": report_attestation,
        "provenance": {
            "checkpoint_meta": {
                "path": str(checkpoint_path),
                "sha256": checkpoint_identity["sha256"],
            },
            "data_audit": {
                "path": str(Path(data_audit_path)),
                "sha256": audit_identity["sha256"],
            },
            "p0_manifest": {
                "path": str(manifest_path),
                "sha256": manifest_identity["sha256"],
            },
            "eval_report": {
                "path": str(Path(report_path)),
                "sha256": report_attestation["report_file_sha256"],
            },
            "tokenizer_dir": str(Path(tokenizer_dir)),
        },
    }


def verify_generated_run_contract(contract: Mapping[str, object]) -> dict:
    """Rebuild a generated contract from its live evidence and compare it exactly."""
    if contract.get("schema") != RUN_CONTRACT_SCHEMA:
        raise ValueError(f"expected schema {RUN_CONTRACT_SCHEMA}")
    provenance = contract.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("P0 run contract has no generated provenance")
    paths = {}
    for name in ("checkpoint_meta", "data_audit", "p0_manifest", "eval_report"):
        item = provenance.get(name)
        if not isinstance(item, Mapping) or not isinstance(item.get("path"), str):
            raise ValueError(f"P0 run contract provenance.{name} is invalid")
        hash_function = file_sha256 if name == "eval_report" else sha256_file
        if hash_function(item["path"]) != item.get("sha256"):
            raise ValueError(f"P0 run contract provenance.{name} hash mismatch")
        paths[name] = item["path"]
    tokenizer_dir = provenance.get("tokenizer_dir")
    if not isinstance(tokenizer_dir, str) or not tokenizer_dir:
        raise ValueError("P0 run contract provenance.tokenizer_dir is invalid")
    inference_parameters = contract.get("inference_parameters", {})
    if not isinstance(inference_parameters, Mapping):
        raise ValueError("P0 run contract inference_parameters must be an object")
    training_seed = contract.get("training_seed")
    if training_seed is not None and (
        isinstance(training_seed, bool) or not isinstance(training_seed, int)
    ):
        raise ValueError("P0 run contract training_seed must be an integer or null")
    report_attestation = contract.get("report_attestation", {})
    if not isinstance(report_attestation, Mapping):
        raise ValueError("P0 run contract report_attestation must be an object")
    rebuilt = build_run_contract(
        paths["checkpoint_meta"],
        paths["data_audit"],
        tokenizer_dir,
        paths["p0_manifest"],
        inference_parameters,
        report_path=paths["eval_report"],
        expected_training_seed=training_seed,
    )
    verify_report_attestation(
        paths["eval_report"],
        report_attestation,
    )
    for field in (
        "training_seed",
        "evaluation_seed",
        "data_fingerprint",
        "tokenizer_fingerprint",
        "train_tokens",
        "eval_suite_fingerprint",
        "inference_parameters",
        "model_config",
        "checkpoint_step",
        "resolved_checkpoint",
        "report_attestation",
        "provenance",
    ):
        if contract.get(field) != rebuilt.get(field):
            raise ValueError(f"P0 run contract field {field} differs from rebuilt evidence")
    return rebuilt
