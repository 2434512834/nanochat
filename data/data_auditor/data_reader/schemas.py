"""Shared data structures for the text audit pipeline."""

import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Literal, Mapping

SCHEMA_VERSION = 1
SampleType = Literal['single', 'multi', 'unknown']
RuleType = Literal['common', 'single', 'multi']
FindingStatus = Literal['hit', 'pass', 'not_applicable', 'error']


@dataclass(frozen=True)
class Message:
    role: str
    text: str | None = field(repr=False)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    source_file: str
    source_record: int | None
    raw: Any = field(default=None, repr=False)
    read_error: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    read_error_scope: str = 'record'

    @property
    def sample_id(self) -> str:
        location = json.dumps([self.source_id, self.source_file, self.source_record])
        return f'sample-{sha256(location.encode("ascii")).hexdigest()}'


@dataclass(frozen=True)
class NormalizedSample:
    sample_id: str
    source_id: str
    source_file: str
    source_record: int | None
    sample_type: SampleType
    messages: tuple[Message, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    raw_fields: Mapping[str, Any] = field(default_factory=dict, repr=False)
    issues: tuple[str, ...] = ()
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class NormalizationResult:
    record: SourceRecord
    sample: NormalizedSample | None = None
    errors: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()

    @property
    def success(self) -> bool:
        return self.sample is not None and not self.errors


@dataclass(frozen=True)
class RuleFinding:
    sample_id: str
    source_id: str
    source_file: str
    source_record: int | None
    sample_type: SampleType
    rule_id: str
    rule_name: str
    rule_type: RuleType
    status: FindingStatus
    severity: str | None = None
    reason: str | None = None
    evidence_summary: str | None = None
    rule_version: str | None = None
    audit_run_id: str | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)
