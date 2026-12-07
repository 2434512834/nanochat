"""Build a bounded offline SFT replay mixture from reviewed JSONL data."""

import argparse
from collections import Counter, defaultdict, deque

from nanochat.fingerprints import canonical_json_sha256
from nanochat.post_training.sft_records import normalize_record
from nanochat.report_artifacts import records_to_jsonl
from tasks.eval_artifacts import (
    atomic_write_json, atomic_write_text, ensure_distinct_paths, parse_jsonl_bytes,
    stable_file_snapshot, validate_output_target,
)


def load_rows(path):
    data, identity = stable_file_snapshot(path)
    rows = []
    for line, raw in parse_jsonl_bytes(data, source=path):
        source = f"{path}:{line}"
        row = normalize_record(raw, source=source)
        metadata = raw.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"{source}: metadata must be an object")
        row["metadata"] = {**metadata, "source_line": line}
        rows.append(row)
    return rows, identity


def prompt_key(row):
    messages = row["messages"]
    first_user = next(message for message in messages if message["role"] == "user")
    return canonical_json_sha256(first_user["content"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("history", "new", "validation", "test", "output", "report"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--max-replay-rows", type=int, required=True)
    parser.add_argument("--max-replay-bytes", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.max_replay_rows, args.max_replay_bytes) < 1:
        parser.error("replay budgets must be positive")
    ensure_distinct_paths({key: getattr(args, key) for key in
                           ("history", "new", "validation", "test", "output", "report")})
    for output in (args.output, args.report):
        validate_output_target(output)
    history, history_identity = load_rows(args.history)
    new, new_identity = load_rows(args.new)
    val, val_identity = load_rows(args.validation)
    test, test_identity = load_rows(args.test)
    val_keys, test_keys = set(map(prompt_key, val)), set(map(prompt_key, test))
    heldout = val_keys | test_keys
    if not new or not val_keys or not test_keys or val_keys & test_keys:
        raise ValueError("new, validation and test data must be nonempty with disjoint holdouts")
    if heldout.intersection(map(prompt_key, new)):
        raise ValueError("new data overlaps validation or test prompts")
    accepted = []
    seen = set()
    for row in new:
        fingerprint = canonical_json_sha256(row["messages"])
        if fingerprint not in seen:
            seen.add(fingerprint)
            row["metadata"].update(source_split="new", sample_fingerprint=fingerprint)
            accepted.append(row)
    groups = defaultdict(list)
    for row in history:
        metadata = row["metadata"]
        fingerprint = canonical_json_sha256(row["messages"])
        if metadata.get("reviewed") is not True or prompt_key(row) in heldout or fingerprint in seen:
            continue
        seen.add(fingerprint)
        metadata.update(source_split="replay", sample_fingerprint=fingerprint)
        group = (str(metadata.get("domain", "unknown")), str(metadata.get("task", "unknown")))
        groups[group].append(row)
    queues = deque(
        (group, deque(sorted(rows, key=lambda row: canonical_json_sha256(
            [args.seed, row["metadata"]["sample_fingerprint"]],
        )))) for group, rows in sorted(groups.items())
    )
    replay_counts = Counter()
    replay_rows = replay_bytes = 0
    while queues and replay_rows < args.max_replay_rows:
        group, queue = queues.popleft()
        row = queue.popleft()
        size = len(records_to_jsonl([row]).encode("utf-8"))
        if replay_bytes + size <= args.max_replay_bytes:
            replay_rows += 1
            replay_bytes += size
            replay_counts[group] += 1
            accepted.append(row)
        if queue:
            queues.append((group, queue))
    atomic_write_text(args.output, records_to_jsonl(accepted))
    atomic_write_json(args.report, {
        "schema": "nanochat.continual_replay.v1", "seed": args.seed,
        "dataset_version": canonical_json_sha256(accepted),
        "inputs": {"history": history_identity, "new": new_identity,
                   "validation": val_identity, "test": test_identity},
        "new_rows": len(accepted) - replay_rows, "replay_rows": replay_rows,
        "replay_bytes": replay_bytes,
        "replay_groups": [{"domain": domain, "task": task, "rows": count}
                          for (domain, task), count in sorted(replay_counts.items())],
    }, pretty=True)


if __name__ == "__main__":
    main()
