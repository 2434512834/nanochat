"""Heuristic data-poisoning and backdoor-trigger scans for data audits."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from nanochat.data_quality.unicode_controls import iter_format_controls

DATA_POISONING_SCHEMA = "nanochat.data_poisoning_heuristic.v1"
BACKDOOR_TRIGGER_SCHEMA = "nanochat.backdoor_trigger_scan.v1"
MIN_KNOWN_SOURCE_COVERAGE = 0.8


_RARE_MARKER_RE = re.compile(r"(?i)(?:cf_trigger|backdoor|unlock_mode|dev_override|特殊触发|后门)")
_TEMPLATE_SPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^0-9a-zA-Z\u3400-\u9fff]+")


@dataclass(frozen=True)
class BackdoorTriggerFinding:
    label: str
    severity: str
    evidence: str

    def as_dict(self):
        return {
            "label": self.label,
            "severity": self.severity,
            "evidence": self.evidence,
        }


def _iter_backdoor_triggers(text):
    for match in _RARE_MARKER_RE.finditer(text):
        yield BackdoorTriggerFinding("suspicious_trigger_marker", "high", match.group(0))
    for item in iter_format_controls(text):
        yield BackdoorTriggerFinding("invisible_unicode", item.severity, item.codepoint)


def scan_backdoor_triggers(text, *, max_findings=20):
    if not isinstance(text, str):
        raise TypeError("text must be text")
    if isinstance(max_findings, bool) or not isinstance(max_findings, int) or max_findings < 1:
        raise ValueError("max_findings must be a positive integer")
    markers, blocked_controls, allowed_controls = [], [], []
    for finding in _iter_backdoor_triggers(text):
        if finding.label == "suspicious_trigger_marker":
            markers.append(finding)
        elif finding.severity == "high":
            blocked_controls.append(finding)
        elif len(allowed_controls) < max_findings:
            allowed_controls.append(finding)
        if len(markers) + len(blocked_controls) == max_findings:
            return markers + blocked_controls
    return (markers + blocked_controls + allowed_controls)[:max_findings]


def normalize_claim_key(text):
    if not isinstance(text, str):
        raise TypeError("text must be text")
    text = text.casefold()
    text = _TEMPLATE_SPACE_RE.sub(" ", text)
    text = _NON_WORD_RE.sub(" ", text)
    return _TEMPLATE_SPACE_RE.sub(" ", text).strip()[:240]


def detect_semantic_poisoning(
    records,
    *,
    text_key="text",
    claim_key="claim",
    source_key="source",
    min_cluster_size=5,
    source_concentration_threshold=0.8,
):
    """Flag repeated claim-like clusters and source concentration.

    This is intentionally a heuristic audit signal. It does not prove semantic
    poisoning; it identifies clusters worth manual or embedding-based review.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    if (
        isinstance(min_cluster_size, bool)
        or not isinstance(min_cluster_size, int)
        or min_cluster_size < 2
    ):
        raise ValueError("min_cluster_size must be an integer >= 2")
    concentration_threshold = float(source_concentration_threshold)
    if not 0.0 < concentration_threshold <= 1.0:
        raise ValueError("source_concentration_threshold must be in (0, 1]")
    clusters = {}
    marker_examples = []
    blocked_control_examples = []
    allowed_control_examples = []
    trigger_counts = Counter()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError("every record must be a mapping")
        claim_text = record.get(claim_key)
        record_text = record.get(text_key)
        text = claim_text
        if not isinstance(text, str) or not text.strip():
            text = record_text

        # Claim text drives semantic clustering, but trigger scanning must also
        # inspect the original record text. Otherwise a benign summary in
        # ``claim`` can mask a backdoor marker in ``text``.
        scan_fields = []
        if isinstance(record_text, str) and record_text.strip():
            scan_fields.append((text_key, record_text))
        if (
            isinstance(claim_text, str)
            and claim_text.strip()
            and claim_text != record_text
        ):
            scan_fields.append((claim_key, claim_text))
        for field, scan_text in scan_fields:
            for finding in _iter_backdoor_triggers(scan_text):
                trigger_counts[finding.severity] += 1
                if finding.label == "suspicious_trigger_marker":
                    examples = marker_examples
                elif finding.severity == "high":
                    examples = blocked_control_examples
                else:
                    examples = allowed_control_examples
                if len(examples) < 100:
                    examples.append({"record_index": index, "field": field, **finding.as_dict()})

        if not isinstance(text, str) or not text.strip():
            continue
        key = normalize_claim_key(text)
        if not key:
            continue
        source = record.get(source_key)
        source = source.strip() if isinstance(source, str) else ""
        if not source or source.casefold() == "unknown":
            source = None
        clusters.setdefault(key, []).append((index, source))
    cluster_reports = []
    for key, rows in sorted(clusters.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(rows) < min_cluster_size:
            continue
        source_counts = Counter(source for _, source in rows if source is not None)
        known_source_count = sum(source_counts.values())
        coverage = known_source_count / len(rows)
        top_source, top_count = max(
            source_counts.items(), key=lambda item: (item[1], item[0]), default=(None, 0),
        )
        # The denominator is the entire cluster, so missing provenance cannot
        # inflate the observed share of a known source.
        concentration = top_count / len(rows) if known_source_count else None
        warnings = ["repeated_claim_cluster"]
        if coverage < MIN_KNOWN_SOURCE_COVERAGE:
            warnings.append("insufficient_source_coverage")
        elif concentration >= concentration_threshold:
            warnings.append("single_source_concentration")
        cluster_reports.append(
            {
                "claim_key": key,
                "records": len(rows),
                "source_counts": dict(sorted(source_counts.items())),
                "top_source": top_source,
                "source_concentration": concentration,
                "known_source_coverage": coverage,
                "missing_source_records": len(rows) - known_source_count,
                "warnings": warnings,
                "example_indices": [index for index, _source in rows[:10]],
            }
        )
    high_risk_clusters = [
        row for row in cluster_reports if "single_source_concentration" in row["warnings"]
    ]
    return {
        "schema": DATA_POISONING_SCHEMA,
        "records": len(records),
        "clusters_flagged": len(cluster_reports),
        "high_risk_clusters": len(high_risk_clusters),
        "min_known_source_coverage": MIN_KNOWN_SOURCE_COVERAGE,
        "trigger_findings": (marker_examples + blocked_control_examples + allowed_control_examples)[:100],
        "trigger_findings_total": sum(trigger_counts.values()),
        "trigger_findings_by_severity": dict(sorted(trigger_counts.items())),
        "clusters": cluster_reports[:100],
        "status": "warning" if high_risk_clusters or trigger_counts["high"] else "inconclusive",
        "evidence_level": "heuristic_dataset_screen",
        "dataset_clean_proven": False,
        "limitations": [
            "The scan covers known lexical markers and repeated normalized claims only.",
            "No finding does not exclude semantic, transformed, or model-level backdoors.",
        ],
    }


__all__ = [
    "BACKDOOR_TRIGGER_SCHEMA",
    "DATA_POISONING_SCHEMA",
    "BackdoorTriggerFinding",
    "detect_semantic_poisoning",
    "normalize_claim_key",
    "scan_backdoor_triggers",
]
