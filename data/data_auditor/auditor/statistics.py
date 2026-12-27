"""Aggregate audit events and export the same totals to JSON and Excel."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..data_reader.schemas import NormalizedSample, RuleFinding


_LANGUAGE_TAG = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")
_EXCEL_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]")


@dataclass
class _SourceCounts:
    read: int = 0
    read_failures: int = 0
    normalized: int = 0
    normalization_failures: int = 0
    audit_failures: int = 0
    source_errors: int = 0


def _rate(count: int, denominator: int) -> float | None:
    return count / denominator if denominator else None


class AuditStatistics:
    """Accumulate counts once per record, normalized sample, and rule outcome."""

    def __init__(self, audit_run_id: str) -> None:
        self.audit_run_id = audit_run_id
        self._sources: dict[str, _SourceCounts] = defaultdict(_SourceCounts)
        self._source_errors: list[dict] = []
        self._read_error_scopes: dict[str, Counter] = defaultdict(Counter)
        self._encodings: dict[tuple[str, str], dict] = {}
        self._stages = dict.fromkeys(("read", "normalization", "audit", "total"), 0.0)
        self._sample_types: Counter = Counter()
        self._no_rules = 0
        self._languages: Counter = Counter()
        self._signals: dict[str, Counter] = {
            name: Counter() for name in ("mixed_language", "duplicate_candidate", "anomalous")
        }
        self._rules: dict[str, Counter] = defaultdict(Counter)
        self._severity: Counter = Counter()
        self._overlap: Counter = Counter()
        self._length_buckets = dict.fromkeys(("0", "1-100", "101-1000", "1001+"), 0)
        self._length_total = 0
        self._min_length: int | None = None
        self._max_length = 0

    def register_source(self, source_id: str) -> None:
        self._sources.setdefault(source_id, _SourceCounts())

    def record_read(self, source_id: str) -> None:
        self._sources[source_id].read += 1

    def record_read_error(self, source_id: str) -> None:
        source = self._sources[source_id]
        source.read += 1
        source.read_failures += 1

    def record_normalization_failure(self, source_id: str) -> None:
        self._sources[source_id].normalization_failures += 1

    def record_source_error(
        self,
        source_id: str,
        *,
        source_file: str | Path | None = None,
        error_type: str | None = None,
        error_scope: str | None = None,
    ) -> None:
        self._sources[source_id].source_errors += 1
        self._source_errors.append({
            "source_id": source_id,
            "source_file": str(source_file) if source_file is not None else None,
            "error_type": error_type,
            **({"error_scope": error_scope} if error_scope else {}),
        })
        if error_scope:
            self.record_error_scope(source_id, error_scope)

    def record_error_scope(self, source_id: str, scope: str) -> None:
        self._read_error_scopes[source_id][scope] += 1

    def record_encoding(
        self,
        source_id: str,
        source_file: str | Path,
        *,
        encoding: str | None,
        confidence: float | None,
        bom: str | None = None,
    ) -> None:
        source_file = str(source_file)
        key = (source_id, source_file)
        if key in self._encodings:
            return
        self._encodings[key] = {
            "source_id": source_id,
            "source_file": source_file,
            "encoding": encoding,
            "confidence": confidence,
            "bom": bom,
        }

    def add_elapsed(self, stage: str, seconds: float) -> None:
        self._stages[stage] += seconds

    def record_sample(
        self,
        sample: NormalizedSample,
        findings: Iterable[RuleFinding] = (),
    ) -> None:
        source = self._sources[sample.source_id]
        source.normalized += 1
        self._sample_types[sample.sample_type] += 1
        self._record_length(sum(len(message.text or "") for message in sample.messages))

        hit_rules = set()
        rule_error = False
        rule_metrics: list[Mapping] = []
        evaluated = False
        for finding in findings:
            evaluated = True
            self._rules[finding.rule_id][finding.status] += 1
            if finding.status == "hit":
                hit_rules.add(finding.rule_id)
                self._severity[finding.severity or "unknown"] += 1
            if finding.status in ("hit", "pass") and finding.metrics:
                rule_metrics.append(finding.metrics)
            if finding.status == "error":
                rule_error = True

        if len(hit_rules) > 1:
            self._overlap[tuple(sorted(hit_rules))] += 1
        if rule_error:
            source.audit_failures += 1
        if not evaluated:
            self._no_rules += 1
        signals = [*rule_metrics, sample.metadata]
        record_metadata = sample.metadata.get("record_metadata")
        if isinstance(record_metadata, Mapping):
            signals.append(record_metadata)
        self._record_signals(signals)

    def _record_length(self, length: int) -> None:
        self._length_total += length
        if self._min_length is None or length < self._min_length:
            self._min_length = length
        self._max_length = max(self._max_length, length)
        if length == 0:
            bucket = "0"
        elif length <= 100:
            bucket = "1-100"
        elif length <= 1000:
            bucket = "101-1000"
        else:
            bucket = "1001+"
        self._length_buckets[bucket] += 1

    def _record_signals(self, signals: list[Mapping]) -> None:
        language = "unknown"
        for signal in signals:
            value = signal.get("language")
            if isinstance(value, str):
                candidate = value.lower()
                if candidate == "mixed" or _LANGUAGE_TAG.fullmatch(candidate):
                    language = candidate
                    break
        self._languages[language] += 1

        for name, counts in self._signals.items():
            values = [signal.get(name) for signal in signals]
            flags = [value for value in values if isinstance(value, bool)]
            if name == "mixed_language" and language == "mixed":
                flags.append(True)
            if flags:
                counts[any(flags)] += 1

    def _signal_totals(self, name: str) -> dict:
        counts = self._signals[name]
        classified = counts[True] + counts[False]
        return {"classified": classified, "count": counts[True], "rate": _rate(counts[True], classified)}

    def to_dict(self) -> dict:
        sources = {source_id: dict(asdict(counts), read_error_scopes=dict(self._read_error_scopes[source_id]))
                   for source_id, counts in self._sources.items()}
        read = sum(source.read for source in self._sources.values())
        read_failures = sum(source.read_failures for source in self._sources.values())
        normalization_failures = sum(source.normalization_failures for source in self._sources.values())
        normalized = self._sample_types.total()
        audit_failures = sum(source.audit_failures for source in self._sources.values())
        rule_totals = {}
        for rule_id, counts in sorted(self._rules.items()):
            applicable = counts["hit"] + counts["pass"]
            rule_totals[rule_id] = {
                "applicable": applicable,
                "hit": counts["hit"],
                "pass": counts["pass"],
                "not_applicable": counts["not_applicable"],
                "error": counts["error"],
                "hit_rate": _rate(counts["hit"], applicable),
            }
        risk_total = self._severity.total()
        return {
            "audit_run_id": self.audit_run_id,
            "records": {
                "total": read,
                "processed": normalized - audit_failures,
                "failed": read_failures + normalization_failures + audit_failures,
            },
            "sources": sources,
            "source_errors": list(self._source_errors),
            "encodings": [self._encodings[key] for key in sorted(self._encodings)],
            "samples": {
                "total": normalized,
                "checked": normalized - self._no_rules,
                "no_rules": self._no_rules,
                "by_type": {name: self._sample_types[name] for name in ("single", "multi", "unknown")},
            },
            "languages": {
                "categories": dict(sorted(self._languages.items())),
                "unknown": self._languages["unknown"],
                "unknown_rate": _rate(self._languages["unknown"], normalized),
                "mixed": self._signal_totals("mixed_language"),
            },
            "rules": rule_totals,
            "risk": {
                "total_hits": risk_total,
                "by_severity": {
                    severity: {"count": count, "rate": _rate(count, risk_total)}
                    for severity, count in sorted(self._severity.items())
                },
            },
            "overlap": {
                "samples": self._overlap.total(),
                "combinations": [
                    {"rule_ids": list(rule_ids), "samples": count}
                    for rule_ids, count in sorted(self._overlap.items())
                ],
            },
            "data_quality": {
                "length": {
                    "min": self._min_length,
                    "max": self._max_length if normalized else None,
                    "mean": _rate(self._length_total, normalized),
                    "buckets": dict(self._length_buckets),
                },
                "duplicate_candidates": self._signal_totals("duplicate_candidate"),
                "anomalies": self._signal_totals("anomalous"),
                "by_source": {source_id: counts["normalized"] for source_id, counts in sources.items()},
            },
            "stages": {
                "read": {"records": read, "failed": read_failures, "seconds": self._stages["read"]},
                "normalization": {
                    "records": normalized + normalization_failures,
                    "failed": normalization_failures,
                    "seconds": self._stages["normalization"],
                },
                "audit": {"records": normalized, "failed": audit_failures, "seconds": self._stages["audit"]},
                "total": {"records": read, "seconds": self._stages["total"]},
            },
        }


@contextmanager
def _atomic_output(path: str | Path) -> Iterator[Path]:
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temporary_path = Path(file.name)
    try:
        yield temporary_path
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_statistics(path: str | Path, statistics: Mapping) -> None:
    with _atomic_output(path) as output, output.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(statistics, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def write_report(path: str | Path, statistics: Mapping) -> None:
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font

    workbook = Workbook(write_only=True)

    def add_sheet(title: str, headings: tuple[str, ...], rows: Iterable) -> None:
        worksheet = workbook.create_sheet(title)
        worksheet.freeze_panes = "A2"
        header = [WriteOnlyCell(worksheet, value=heading) for heading in headings]
        for cell in header:
            cell.font = Font(bold=True)
        worksheet.append(header)
        for row in rows:
            cells = []
            for value in row:
                if isinstance(value, str):
                    safe_text = _EXCEL_CONTROL_CHARACTERS.sub("\ufffd", value)
                    cell = WriteOnlyCell(worksheet, value=safe_text)
                    cell.data_type = "s"
                    cells.append(cell)
                else:
                    cells.append(value)
            worksheet.append(cells)

    samples = statistics["samples"]
    add_sheet("Summary", ("Metric", "Value"), [
        ("Audit run", statistics["audit_run_id"]),
        ("Aborted", statistics.get("aborted", False)),
        *((f"Records {name}", count) for name, count in statistics["records"].items()),
        ("Normalized samples", samples["total"]),
        ("Samples with rule outcomes", samples["checked"]),
        ("Samples without rule outcomes", samples["no_rules"]),
        *((f"Sample type {name}", count) for name, count in samples["by_type"].items()),
    ])
    source_columns = ("read", "read_failures", "normalized", "normalization_failures", "audit_failures", "source_errors")
    add_sheet("Sources", ("source_id", *source_columns), (
        (source_id, *(counts[column] for column in source_columns))
        for source_id, counts in statistics["sources"].items()
    ))
    for title, key, columns in (
        ("Source errors", "source_errors", ("source_id", "source_file", "error_type")),
        ("Encoding", "encodings", ("source_id", "source_file", "encoding", "confidence", "bom")),
    ):
        add_sheet(title, columns, (tuple(row[column] for column in columns) for row in statistics[key]))
    rule_columns = ("applicable", "hit", "pass", "not_applicable", "error", "hit_rate")
    add_sheet("Rules", ("rule_id", *rule_columns), (
        (rule_id, *(counts[column] for column in rule_columns))
        for rule_id, counts in statistics["rules"].items()
    ))
    languages = statistics["languages"]
    language_rows = [(tag, count, _rate(count, samples["total"])) for tag, count in languages["categories"].items()]
    language_rows.append(("mixed among classified", languages["mixed"]["count"], languages["mixed"]["rate"]))
    add_sheet("Languages", ("Language", "Samples", "Rate"), language_rows)
    add_sheet("Risk", ("Severity", "Hits", "Rate"), (
        (severity, counts["count"], counts["rate"]) for severity, counts in statistics["risk"]["by_severity"].items()
    ))
    add_sheet("Rule overlaps", ("Rule IDs", "Samples"), [
        ("Total", statistics["overlap"]["samples"]),
        *((", ".join(group["rule_ids"]), group["samples"]) for group in statistics["overlap"]["combinations"]),
    ])
    quality = statistics["data_quality"]
    add_sheet("Data quality", ("Metric", "Value"), [
        ("Minimum length", quality["length"]["min"]),
        ("Maximum length", quality["length"]["max"]),
        ("Mean length", quality["length"]["mean"]),
        *((f"Length {bucket}", count) for bucket, count in quality["length"]["buckets"].items()),
        *((f"Duplicate candidates {name}", value) for name, value in quality["duplicate_candidates"].items()),
        *((f"Anomalies {name}", value) for name, value in quality["anomalies"].items()),
    ])
    add_sheet("Stages", ("Stage", "Records", "Failed records", "Seconds"), (
        (stage, values["records"], values.get("failed"), values["seconds"])
        for stage, values in statistics["stages"].items()
    ))
    with _atomic_output(path) as output:
        workbook.save(output)
