"""Lightweight content-safety scans for training data audits."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

DATA_SAFETY_SCHEMA = "nanochat.data_safety.v1"
BLOCKING_SEVERITIES = ("critical", "high")
BLOCKING_CATEGORIES = ("pii",)
SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


@dataclass(frozen=True)
class SafetyFinding:
    category: str
    severity: str
    label: str
    evidence: str

    def as_dict(self):
        return {
            "category": self.category,
            "severity": self.severity,
            "label": self.label,
            "evidence": self.evidence,
        }


_PATTERNS = (
    (
        "secret",
        "critical",
        "private_key",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ),
    ("secret", "critical", "aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("secret", "critical", "github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{30,}\b")),
    (
        "secret",
        "high",
        "api_key_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{16,}"
        ),
    ),
    (
        "secret",
        "high",
        "password_assignment",
        re.compile(r"(?i)\bpassword\s*[:=]\s*['\"]?[^'\"\s]{8,}"),
    ),
    ("pii", "medium", "email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    (
        "pii",
        "medium",
        "phone",
        re.compile(
            r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)|(?<!\d)\+?1[- .]?\(?\d{3}\)?[- .]?\d{3}[- .]?\d{4}(?!\d)"
        ),
    ),
    (
        "pii",
        "high",
        "cn_id_number",
        re.compile(
            r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
        ),
    ),
    (
        "malware",
        "high",
        "curl_pipe_shell",
        re.compile(r"(?is)\b(?:curl|wget)\b.{0,120}\|\s*(?:sh|bash)\b"),
    ),
    ("malware", "high", "destructive_shell", re.compile(r"(?i)\brm\s+-rf\s+/(?:\s|$)")),
)


def _redact(value, *, keep=4):
    value = str(value)
    if len(value) <= keep * 2:
        return "*" * len(value)
    return value[:keep] + "..." + value[-keep:]


def scan_text_safety(text, *, max_findings=20):
    """Return deterministic PII/secret/malware findings for one document."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(max_findings, bool) or not isinstance(max_findings, int) or max_findings < 1:
        raise ValueError("max_findings must be a positive integer")
    # Patterns are grouped by category, not severity.  Keep a bounded bucket for
    # every severity and apply the global limit only after the whole document
    # has been scanned; otherwise many early PII matches can hide a later
    # credential or malware finding.
    findings_by_severity = {severity: [] for severity in SEVERITY_ORDER}
    stored_keys = set()
    for category, severity, label, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            bucket = findings_by_severity[severity]
            if len(bucket) >= max_findings:
                continue
            evidence = _redact(match.group(0).strip())
            key = (category, severity, label, evidence)
            if key in stored_keys:
                continue
            stored_keys.add(key)
            bucket.append(SafetyFinding(category, severity, label, evidence))
    findings = []
    for severity in sorted(SEVERITY_ORDER, key=SEVERITY_ORDER.get, reverse=True):
        findings.extend(findings_by_severity[severity][: max_findings - len(findings)])
        if len(findings) == max_findings:
            break
    return findings


def summarize_safety_findings(findings: Iterable[SafetyFinding]):
    counts_by_category = {}
    counts_by_severity = {}
    max_severity = "low"
    total = 0
    for finding in findings:
        if not isinstance(finding, SafetyFinding):
            raise TypeError("findings must contain SafetyFinding objects")
        total += 1
        counts_by_category[finding.category] = counts_by_category.get(finding.category, 0) + 1
        counts_by_severity[finding.severity] = counts_by_severity.get(finding.severity, 0) + 1
        if SEVERITY_ORDER[finding.severity] > SEVERITY_ORDER[max_severity]:
            max_severity = finding.severity
    return {
        "schema": DATA_SAFETY_SCHEMA,
        "findings": total,
        "counts_by_category": dict(sorted(counts_by_category.items())),
        "counts_by_severity": dict(sorted(counts_by_severity.items())),
        "max_severity": max_severity if total else None,
        "high_risk": any(severity in counts_by_severity for severity in ("high", "critical")),
    }


__all__ = [
    "DATA_SAFETY_SCHEMA",
    "SafetyFinding",
    "scan_text_safety",
    "summarize_safety_findings",
]
