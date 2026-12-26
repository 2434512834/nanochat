"""Run the text audit from the repository or directly as a script."""

import argparse
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import uuid4

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "data_auditor"

from data.corpus_config import DuplicateConfigKey, load_corpus_config

from .auditor.audit_results import FindingWriter
from .auditor.statistics import AuditStatistics, write_report, write_statistics
from .auditor.structure import SourceStructure
from .data_reader.loader import SUPPORTED_FORMATS, SourcePathConflict, iter_records, source_extensions
from .data_reader.normalizer import normalize_record, validate_normalizer_config
from .data_reader.schemas import NormalizedSample, RuleFinding
from .rules import Rule
from .rules.registry import RULE_IDS, rules_for_source


AUDITOR_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AUDITOR_DIR.parent
OUTPUT_NAMES = ("findings.jsonl", "statistics.json", "report.xlsx")
DEFAULT_BATCH_SIZE = 1024
FINDING_STATUSES = {"hit", "pass", "not_applicable", "error"}


class AuditConfigError(ValueError):
    """An invalid audit configuration or unsafe output destination."""


def load_sources(config_path: Path) -> list[dict[str, Any]]:
    try:
        with config_path.open(encoding="utf-8-sig") as stream:
            config = load_corpus_config(stream)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        position = f"（第 {mark.line + 1} 行，第 {mark.column + 1} 列）" if mark else ""
        reason = "数据源配置键重复" if isinstance(exc, DuplicateConfigKey) else "无法解析数据源配置"
        raise AuditConfigError(f"{reason} {config_path}{position}") from None
    except UnicodeError:
        raise AuditConfigError(f"数据源配置必须使用 UTF-8 编码：{config_path}") from None
    if not isinstance(config, dict) or not isinstance(config.get("sources"), list):
        raise AuditConfigError("配置必须包含 sources 列表")

    sources = []
    source_ids = set()
    for position, source in enumerate(config["sources"], 1):
        if not isinstance(source, dict):
            raise AuditConfigError(f"sources 第 {position} 项必须是配置对象")
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise AuditConfigError(f"sources 第 {position} 项缺少有效的 source_id")
        if source_id in source_ids:
            raise AuditConfigError(f"source_id 重复：{source_id}")
        source_ids.add(source_id)
        enabled = source.get("enabled", True)
        if not isinstance(enabled, bool):
            raise AuditConfigError(f"数据源 {source_id} 的 enabled 必须是 true 或 false")
        if enabled:
            sources.append(source)
    return sources


def _protect_inputs(
    sources: Sequence[Mapping[str, Any]],
    config_path: Path,
    output_dir: Path,
    project_root: Path,
) -> set[Path]:
    try:
        outputs = {(output_dir / name).resolve() for name in OUTPUT_NAMES}
        outputs.update((output_dir.resolve() / name) for name in OUTPUT_NAMES)
    except (OSError, RuntimeError) as exc:
        raise AuditConfigError(f"无法解析审计输出路径：{output_dir}") from exc
    if config_path.resolve() in outputs:
        raise AuditConfigError("审计输出和数据源配置路径重叠，请指定其他输出目录")
    for source in sources:
        configured_path = source.get("path")
        if not isinstance(configured_path, str) or not configured_path or "\0" in configured_path:
            continue
        try:
            path = (project_root / configured_path).resolve()
            file_format = source.get("format")
            extensions = (source_extensions(source) if isinstance(file_format, str)
                          and file_format.lower() in SUPPORTED_FORMATS else ())
            scans_outputs = path.is_dir() and any(
                output.is_relative_to(path) and output.suffix.lower() in extensions
                for output in outputs
            )
        except (OSError, RuntimeError, ValueError):
            # The reader reports the invalid path with its source identifier.
            continue
        if path in outputs or scans_outputs:
            raise AuditConfigError(
                f"审计输出和数据源 {source['source_id']} 的路径重叠，请指定其他输出目录"
            )
    return outputs


def _validate_source(source: Mapping[str, Any]) -> None:
    path = source.get("path")
    if not isinstance(path, str) or not path or "\0" in path:
        raise AuditConfigError("缺少有效的 path")
    file_format = source.get("format")
    if not isinstance(file_format, str) or file_format.lower() not in SUPPORTED_FORMATS:
        raise AuditConfigError(f"format 必须为 {', '.join(sorted(SUPPORTED_FORMATS))} 之一")
    if not isinstance(source.get("source_metadata", {}), dict):
        raise AuditConfigError("source_metadata 必须是映射")
    source_extensions(source)
    validate_normalizer_config(source)


def _evaluate(rule: Rule, sample: NormalizedSample, run_id: str) -> RuleFinding:
    try:
        finding = rule.evaluate(sample)
        if not isinstance(finding, RuleFinding) or finding.status not in FINDING_STATUSES:
            raise ValueError("Invalid rule finding")
    except Exception:
        return RuleFinding(
            sample.sample_id,
            sample.source_id,
            sample.source_file,
            sample.source_record,
            sample.sample_type,
            rule.rule_id,
            rule.rule_name,
            rule.rule_type,
            "error",
            rule_version=rule.rule_version,
            audit_run_id=run_id,
        )
    return replace(
        finding,
        sample_id=sample.sample_id,
        source_id=sample.source_id,
        source_file=sample.source_file,
        source_record=sample.source_record,
        sample_type=sample.sample_type,
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        rule_type=rule.rule_type,
        rule_version=rule.rule_version,
        audit_run_id=run_id,
    )


def _record_source_error(
    stats: AuditStatistics,
    writer: FindingWriter | None,
    source_id: str,
    source_file: str | None,
    run_id: str,
    error: str,
    error_type: str,
) -> None:
    print(f"数据源 {source_id} 读取失败 [{source_file or '未配置路径'}]：{error}", file=sys.stderr)
    stats.record_source_error(source_id, source_file=source_file, error_type=error_type)
    if writer is not None:
        writer.write_record_error(
            source_id=source_id, source_file=source_file, source_record=None,
            audit_run_id=run_id, stage="source",
        )


def _publish_reports(staging: Path, output_dir: Path) -> None:
    # WSL runs the audit on Linux. Serialize publication without leaving a lock file.
    import fcntl

    directory = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        for name in OUTPUT_NAMES:
            if (output_dir / name).is_dir():
                raise IsADirectoryError(f"报告输出路径已被目录占用：{output_dir / name}")
        for name in OUTPUT_NAMES:
            (staging / name).replace(output_dir / name)
    finally:
        os.close(directory)


def run_audit(
    config_path: Path,
    output_dir: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    rules: Sequence[Rule] | None = None,
    rule_ids: Sequence[str] | None = None,
    batch_size: int | None = None,
    stop_on_rule_error: bool = False,
    write_reports: bool = True,
    collect_structure: bool = False,
) -> dict[str, Any]:
    started_at = perf_counter()
    if batch_size is not None and batch_size < 1:
        raise AuditConfigError("批次大小必须为正整数")
    sources = load_sources(config_path)
    if rule_ids is not None:
        if rules is not None:
            raise AuditConfigError("rules 与 rule_ids 不能同时指定")
        missing = set(rule_ids) - RULE_IDS
        if missing:
            raise AuditConfigError(f"审计规则未注册：{', '.join(sorted(missing))}")
    protected_paths = _protect_inputs(sources, config_path, output_dir, project_root) if write_reports else set()

    run_id = uuid4().hex
    stats = AuditStatistics(run_id)
    structures = {source['source_id']: SourceStructure() for source in sources} if collect_structure else {}
    aborted = False

    for source in sources:
        stats.register_source(source["source_id"])
    with ExitStack() as stack:
        staging = None
        if write_reports:
            output_dir.mkdir(parents=True, exist_ok=True)
            staging = Path(stack.enter_context(TemporaryDirectory(dir=output_dir, prefix=".audit-run-")))
        with ExitStack() as events:
            writer = (events.enter_context(FindingWriter(staging / "findings.jsonl",
                                                         batch_size=batch_size or DEFAULT_BATCH_SIZE))
                      if staging is not None else None)
            for source in sources:
                aborted = _audit_source(
                    source, project_root, protected_paths, batch_size, rules, rule_ids,
                    stop_on_rule_error, stats, writer, run_id, structures.get(source['source_id']),
                )
                if aborted:
                    break

        stats.add_elapsed("total", perf_counter() - started_at)
        result = stats.to_dict()
        result["aborted"] = aborted
        for source_id, structure in structures.items():
            result["sources"][source_id].update(structure.to_dict())
        if staging is not None:
            write_statistics(staging / "statistics.json", result)
            write_report(staging / "report.xlsx", result)
            _publish_reports(staging, output_dir)
    return result


def _audit_source(
    source: Mapping[str, Any],
    root: Path,
    protected_paths: set[Path],
    batch_size: int | None,
    rules: Sequence[Rule] | None,
    rule_ids: Sequence[str] | None,
    stop_on_rule_error: bool,
    stats: AuditStatistics,
    writer: FindingWriter | None,
    run_id: str,
    structure: SourceStructure | None,
) -> bool:
    source_id = source["source_id"]
    configured_path = source.get("path")
    source_path = configured_path if isinstance(configured_path, str) else None
    try:
        _validate_source(source)
        selected = rules_for_source(source, rules=rules, rule_ids=rule_ids)
        rules_by_type = {
            sample_type: tuple(rule for rule in selected if rule.rule_type in ("common", sample_type))
            for sample_type in ("single", "multi", "unknown")
        }
    except ValueError as exc:
        _record_source_error(stats, writer, source_id, source_path, run_id, str(exc), "configuration")
        return False

    def capture_file_metadata(path: Path, metadata: Mapping[str, Any]) -> None:
        if metadata:
            stats.record_encoding(
                source_id,
                path,
                encoding=metadata.get("encoding"),
                confidence=metadata.get("encoding_confidence"),
                bom=metadata.get("encoding_bom"),
            )

    records = iter_records(
        source, base_dir=root, batch_size=batch_size,
        protected_paths=protected_paths, on_file=capture_file_metadata,
    )
    try:
        while True:
            read_started = perf_counter()
            try:
                record = next(records)
            except StopIteration:
                return False
            except SourcePathConflict as exc:
                raise AuditConfigError(
                    f"审计输出和数据源 {source_id} 的路径重叠，请指定其他输出目录。{exc}"
                ) from exc
            except (OSError, ValueError) as exc:
                _record_source_error(
                    stats, writer, source_id, source_path, run_id, str(exc), type(exc).__name__,
                )
                return False
            finally:
                stats.add_elapsed("read", perf_counter() - read_started)

            if record.read_error:
                if record.source_record is None:
                    _record_source_error(
                        stats, writer, source_id, record.source_file, run_id,
                        record.read_error, "read_error",
                    )
                else:
                    stats.record_read_error(source_id)
                    if writer is not None:
                        writer.write_record_error(
                            source_id=source_id, source_file=record.source_file,
                            source_record=record.source_record, sample_id=record.sample_id,
                            audit_run_id=run_id, stage="read",
                        )
                continue

            stats.record_read(source_id)
            normalization_started = perf_counter()
            normalized = normalize_record(record, source)
            if structure is not None:
                structure.observe(normalized, source)
            stats.add_elapsed("normalization", perf_counter() - normalization_started)
            sample = normalized.sample
            if not normalized.success or sample is None:
                stats.record_normalization_failure(source_id)
                if writer is not None:
                    writer.write_record_error(
                        source_id=source_id, source_file=record.source_file,
                        source_record=record.source_record, sample_id=record.sample_id,
                        audit_run_id=run_id, stage="normalization",
                    )
                continue

            audit_started = perf_counter()
            findings = []
            for rule in rules_by_type[sample.sample_type]:
                finding = _evaluate(rule, sample, run_id)
                if structure is not None and finding.status == "hit":
                    structure.rule_hits[rule.rule_id] += 1
                if writer is not None:
                    writer.write(finding)
                findings.append(finding)
                if stop_on_rule_error and finding.status == "error":
                    break
            stats.record_sample(sample, findings)
            stats.add_elapsed("audit", perf_counter() - audit_started)
            if stop_on_rule_error and findings and findings[-1].status == "error":
                return True
    finally:
        records.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="流式检查语料结构和文本规则")
    parser.add_argument("--config", type=Path, default=AUDITOR_DIR / "sources.yaml", help="数据源配置文件")
    parser.add_argument("--output-dir", type=Path, default=AUDITOR_DIR / "outputs", help="报告输出目录")
    parser.add_argument("--batch-size", type=int, help="覆盖 Parquet 批次及结果刷新大小")
    parser.add_argument("--rules", nargs="+", metavar="RULE_ID", help="仅执行指定规则，默认执行已注册规则")
    parser.add_argument("--on-rule-error", choices=("continue", "stop"), default="continue", help="规则异常处理方式")
    parser.add_argument("--no-reports", action="store_true", help="执行审计但不生成报告文件")
    parser.add_argument("--structure", action="store_true", help="在终端显示各来源的字段类型、角色、轮次与规则命中，不写报告")
    args = parser.parse_args(argv)
    started_at = perf_counter()
    try:
        result = run_audit(
            args.config,
            args.output_dir,
            rule_ids=args.rules,
            batch_size=args.batch_size,
            stop_on_rule_error=args.on_rule_error == "stop",
            write_reports=not (args.no_reports or args.structure),
            collect_structure=args.structure,
        )
    except (AuditConfigError, OSError) as exc:
        parser.exit(2, f"审计无法完成：{exc}\n")

    records = result["records"]
    source_errors = sum(source["source_errors"] for source in result["sources"].values())
    elapsed = perf_counter() - started_at
    if args.structure:
        summary = json.dumps(result["sources"], ensure_ascii=False, indent=2)
        print(summary.encode("utf-8", errors="backslashreplace").decode("utf-8"))
    elif not args.no_reports:
        print(
            f"总样本 {records['total']}，成功 {records['processed']}，失败 {records['failed']}，"
            f"未执行规则 {result['samples']['no_rules']}，来源错误 {source_errors}，耗时 {elapsed:.2f} 秒"
        )
    return int(bool(records["failed"] or source_errors or result["aborted"]))


if __name__ == "__main__":
    raise SystemExit(main())
