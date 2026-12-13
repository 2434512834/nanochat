"""Report proposed next-run mixture weights from measured supervised Tokens.

Examples:
  python -m scripts.mix_calibration --checkpoint-meta meta_000100.json \
      --targets-json desired.json --field domain
  python -m scripts.mix_calibration --audit-db exposures_rank0.sqlite3 \
      --audit-db exposures_rank1.sqlite3 --targets-json desired.json

The command prints advice; it never changes a dataset or a training run.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from nanochat.mix_calibration import calibrate_mixture


def _read_json_mapping(path: str) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def counts_from_checkpoint(path: str, field: str) -> dict[str, int]:
    """Read Base committed-token totals or an explicit SFT task summary."""
    meta = _read_json_mapping(path)
    if field in ("domain", "source_id"):
        key = "domain_supervised_tokens" if field == "domain" else "source_supervised_tokens"
        loop_state = meta.get("loop_state") or {}
        if not isinstance(loop_state, dict):
            raise ValueError("checkpoint loop_state is not a JSON object")
        counts = loop_state.get(key)
    else:
        counts = meta.get("sft_task_supervised_tokens")
    if not isinstance(counts, dict) or not counts:
        raise ValueError(f"checkpoint lacks measured {field} supervised-Token counts")
    return counts


def counts_from_audit(paths: list[str], field: str) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """Aggregate exact global per-sample exposures across rank SQLite files."""
    if field not in ("domain", "source_id"):
        raise ValueError("audit databases support domain or source_id grouping")
    if not paths:
        raise ValueError("at least one audit database is required")
    connection = sqlite3.connect(":memory:", uri=True)
    try:
        relations = []
        seen_paths = set()
        for index, raw_path in enumerate(paths):
            path = Path(raw_path).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            if path in seen_paths:
                raise ValueError(f"audit database was supplied twice: {path}")
            seen_paths.add(path)
            alias = f"rank{index}"
            connection.execute(f"ATTACH DATABASE ? AS {alias}", (path.as_uri() + "?mode=ro",))
            relations.append(
                f"SELECT {field} AS label, sample_id, supervised_tokens FROM {alias}.exposures"
            )
        union = " UNION ALL ".join(relations)
        rows = connection.execute(f"""
            SELECT label, SUM(supervised_tokens), COUNT(*), COUNT(DISTINCT sample_id)
            FROM ({union}) GROUP BY label ORDER BY label
        """).fetchall()
        return (
            {label: int(tokens) for label, tokens, _, _ in rows},
            {label: int(exposures) for label, _, exposures, _ in rows},
            {label: int(unique) for label, _, _, unique in rows},
        )
    finally:
        connection.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint-meta", help="Base/SFT checkpoint metadata JSON")
    source.add_argument("--audit-db", action="append", help="per-rank exposure SQLite; repeat for each rank")
    source.add_argument("--counts-json", help="JSON mapping label to measured supervised Token count")
    parser.add_argument("--targets-json", required=True, help="JSON mapping label to desired fraction")
    parser.add_argument("--field", choices=("domain", "source_id", "task"), default="domain")
    parser.add_argument("--min-weight", type=float, default=0.25)
    parser.add_argument("--max-weight", type=float, default=4.0)
    parser.add_argument("--repeat-threshold", type=float, default=4.0)
    args = parser.parse_args(argv)
    try:
        targets = _read_json_mapping(args.targets_json)
        exposures = unique = None
        if args.checkpoint_meta:
            counts = counts_from_checkpoint(args.checkpoint_meta, args.field)
        elif args.audit_db:
            counts, exposures, unique = counts_from_audit(args.audit_db, args.field)
        else:
            counts = _read_json_mapping(args.counts_json)
        report = calibrate_mixture(
            counts, targets, min_weight=args.min_weight, max_weight=args.max_weight,
            exposure_counts=exposures, unique_samples=unique,
            repeat_threshold=args.repeat_threshold,
        ).as_report()
    except (OSError, sqlite3.DatabaseError, TypeError, ValueError) as error:
        parser.error(str(error))
    report["grouping"] = args.field
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
