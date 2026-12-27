"""Write audit events without exposing corpus text in the findings file."""

import json
from pathlib import Path
from typing import BinaryIO

from ..data_reader.schemas import RuleFinding

_INTEGER_METRICS = {'replacement_characters', 'control_characters', 'surrogates', 'missing_required_fields',
                    'blank_columns', 'invalid_columns', 'unicode_columns', 'identical_raw', 'identical_normalized'}


class FindingWriter:
    """Append complete JSON lines, flushing each batch and on exit."""

    def __init__(self, path: str | Path, *, batch_size: int = 100) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.path = Path(path)
        self.batch_size = batch_size
        self._file: BinaryIO | None = None
        self._pending: list[bytes] = []

    def __enter__(self) -> "FindingWriter":
        self._file = self.path.open("a+b", buffering=0)
        if self._file.tell():
            self._file.seek(-1, 2)
            if self._file.read(1) != b"\n":
                self._file.close()
                self._file = None
                raise ValueError(f"Findings file ends with an incomplete line: {self.path}")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            if exc_type is None:
                self.flush()
        finally:
            if self._file is not None:
                self._file.close()
                self._file = None
            self._pending.clear()

    def _append(self, event: dict) -> None:
        if self._file is None:
            raise ValueError("FindingWriter must be opened with a context manager")
        line = json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
        self._pending.append(line.encode("utf-8"))
        if len(self._pending) >= self.batch_size:
            self.flush()

    def write(self, finding: RuleFinding) -> None:
        reason = "[REDACTED]" if finding.reason else None
        if finding.status == "error":
            reason = "rule_execution_error"
        event = {
            "event": "rule_finding",
            "sample_id": finding.sample_id,
            "source_id": finding.source_id,
            "source_file": str(finding.source_file) if finding.source_file is not None else None,
            "source_record": finding.source_record,
            "sample_type": finding.sample_type,
            "rule_id": finding.rule_id,
            "rule_name": finding.rule_name,
            "rule_type": finding.rule_type,
            "status": finding.status,
            "severity": finding.severity,
            "reason": reason,
            "evidence_summary": "[REDACTED]" if finding.evidence_summary else None,
            "rule_version": finding.rule_version,
            "audit_run_id": finding.audit_run_id,
        }
        metrics = {k: v for k, v in finding.metrics.items()
                   if k in _INTEGER_METRICS and type(v) is int and 0 <= v <= 2**63 - 1}
        if metrics:
            event["metrics"] = metrics
        self._append(event)

    def write_record_error(
        self,
        *,
        source_id: str,
        source_file: str | Path | None,
        source_record: int | None,
        audit_run_id: str,
        stage: str,
        sample_id: str | None = None,
        error_scope: str | None = None,
    ) -> None:
        reasons = {
            "read": "malformed_record",
            "normalization": "normalization_failed",
            "source": "source_read_failed",
        }
        self._append({
            "event": "source_error" if stage == "source" else "record_error",
            "sample_id": sample_id,
            "source_id": source_id,
            "source_file": str(source_file) if source_file is not None else None,
            "source_record": source_record,
            "status": "error",
            "stage": stage,
            "reason": reasons[stage],
            "audit_run_id": audit_run_id,
            **({"error_scope": error_scope} if error_scope else {}),
        })

    def flush(self) -> None:
        if not self._pending or self._file is None:
            return
        payload = b"".join(self._pending)
        offset = self._file.seek(0, 2)
        try:
            if self._file.write(payload) != len(payload):
                raise OSError("Incomplete write to findings file")
        except BaseException:
            self._file.truncate(offset)
            raise
        self._pending.clear()
