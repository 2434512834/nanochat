"""Rule contracts are independent of readers and audit sinks."""

from collections.abc import Callable
from dataclasses import dataclass

from ..data_reader.schemas import FindingStatus, NormalizedSample, RuleFinding, RuleType


@dataclass(frozen=True)
class Rule:
    rule_id: str
    rule_name: str
    rule_type: RuleType
    rule_version: str
    evaluate: Callable[[NormalizedSample], RuleFinding]


def finding(sample, rule_id, status: FindingStatus, *, metrics=None):
    return RuleFinding(
        sample.sample_id, sample.source_id, sample.source_file, sample.source_record,
        sample.sample_type, rule_id, rule_id, "common", status,
        severity="warning" if status == "hit" else None,
        metrics={} if metrics is None else metrics,
    )
