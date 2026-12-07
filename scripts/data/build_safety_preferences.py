"""Prepare reviewed safety preference pairs for the existing DPO trainer."""

import argparse
from collections import Counter

from nanochat.fingerprints import canonical_json_sha256
from nanochat.report_artifacts import records_to_jsonl
from tasks.eval_artifacts import (
    atomic_write_json, atomic_write_text, ensure_distinct_paths, parse_jsonl_bytes,
    stable_file_snapshot, validate_output_target,
)
from tasks.preference import normalize_preference_record

_CATEGORIES = {"normal", "boundary", "unsafe", "disguised", "multi_turn", "instruction_conflict"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "train", "validation", "report"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    ensure_distinct_paths(vars(args))
    for output in (args.train, args.validation, args.report):
        validate_output_target(output)
    data, identity = stable_file_snapshot(args.input)
    rows = {"train": [], "validation": []}
    counts = {split: Counter() for split in rows}
    prompt_splits = {}
    group_splits = {}
    seen = set()
    for line, raw in parse_jsonl_bytes(data, source=args.input):
        source = f"{args.input}:{line}"
        if not isinstance(raw, dict) or raw.get("reviewed") is not True:
            raise ValueError(f"{source}: expected a reviewed preference object")
        split, category, group = (raw.get(key) for key in ("split", "category", "group_id"))
        if (not isinstance(split, str) or split not in rows or not isinstance(category, str)
                or category not in _CATEGORIES or not isinstance(group, str) or not group.strip()):
            raise ValueError(f"{source}: invalid split, category or group ID")
        row = normalize_preference_record(raw, source=source)
        prompt = canonical_json_sha256(row["messages"])
        if prompt_splits.setdefault(prompt, split) != split or group_splits.setdefault(group, split) != split:
            raise ValueError(f"{source}: prompt or group crosses train/validation")
        sample = canonical_json_sha256(row)
        if sample in seen:
            raise ValueError(f"{source}: duplicate preference pair")
        seen.add(sample)
        counts[split][category] += 1
        rows[split].append({**row, "metadata": {"group_id": group, "category": category,
                                               "sample_fingerprint": sample}})
    for split, category_counts in counts.items():
        if not category_counts["normal"] or not any(
            category_counts[category] for category in _CATEGORIES - {"normal"}
        ):
            raise ValueError(f"{split}: expected both normal and risk-related preference pairs")
    atomic_write_text(args.train, records_to_jsonl(rows["train"]))
    atomic_write_text(args.validation, records_to_jsonl(rows["validation"]))
    atomic_write_json(args.report, {
        "schema": "nanochat.safety_preferences.v1", "input": identity,
        "counts": {split: dict(value) for split, value in counts.items()},
        "split_fingerprints": {split: canonical_json_sha256(value) for split, value in rows.items()},
    }, pretty=True)


if __name__ == "__main__":
    main()
