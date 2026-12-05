"""Audit human-assigned Train and Val together across Base, SFT, and RL."""

import argparse
import json
from pathlib import Path

from data.rl.prepare_rl_parquet import iter_input as iter_rl_records
from data.sft.records import iter_records as iter_sft_records
from nanochat.data_quality.article_lineage import article_isolation, article_keys, record_metadata
from nanochat.data_quality.data_integrity import iter_base_article_rows
from nanochat.fingerprints import canonical_json_sha256


def _rows(base_dirs, sft_paths, rl_paths, split):
    for directory in base_dirs:
        yield from iter_base_article_rows(directory, split)
    for paths, reader in ((sft_paths, iter_sft_records), (rl_paths, iter_rl_records)):
        for path in paths:
            for source, record in reader(path):
                yield source, article_keys(record_metadata(record, source=source), source=source)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, action="append", default=[])
    for stage in ("sft", "rl"):
        for split in ("train", "val"):
            parser.add_argument(f"--{stage}-{split}", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    if not (args.base_dir or args.sft_train or args.rl_train):
        parser.error("at least one explicit training source is required")
    if not (args.base_dir or args.sft_val or args.rl_val):
        parser.error("at least one explicit validation source is required")
    report = article_isolation(
        _rows(args.base_dir, args.sft_train, args.rl_train, "train"),
        _rows(args.base_dir, args.sft_val, args.rl_val, "val"),
    )
    report["schema"] = "nanochat.article_isolation_audit.v1"
    report["status"] = "passed" if report["formal_training_allowed"] else "blocked"
    report["report_fingerprint"] = canonical_json_sha256(report, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["formal_training_allowed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
