"""Prepare first-turn DPO pairs from original human-ranked OASST2 siblings."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def ranked_pairs(source):
    columns = ["message_id", "parent_id", "message_tree_id", "text", "role", "lang",
               "rank", "review_result", "deleted", "synthetic"]
    parents = {}
    children = defaultdict(list)
    for batch in pq.ParquetFile(source).iter_batches(columns=columns):
        for row in batch.to_pylist():
            if row["deleted"] or row["synthetic"] or not row["review_result"] or not row["text"].strip():
                continue
            if row["parent_id"] is None and row["role"] == "prompter":
                parents[row["message_id"]] = row
            elif row["role"] == "assistant" and row["rank"] is not None and row["rank"] >= 0:
                children[row["parent_id"]].append(row)
    for key, parent in sorted(parents.items()):
        siblings = sorted((row for row in children[key] if row["lang"] == parent["lang"]
                           and row["message_tree_id"] == parent["message_tree_id"]),
                          key=lambda row: (row["rank"], row["message_id"]))
        if len(siblings) < 2:
            continue
        chosen, rejected = siblings[0], siblings[-1]
        # Byte-level BPE can use one token per UTF-8 byte. Leave room for chat markers.
        max_bytes = len(parent["text"].encode()) + max(len(row["text"].encode()) for row in (chosen, rejected))
        if (max_bytes <= 1900 and chosen["rank"] < rejected["rank"]
                and chosen["text"].strip() != rejected["text"].strip()):
            yield {
                "prompt": parent["text"], "chosen": chosen["text"], "rejected": rejected["text"],
                "sample_id": key, "group_id": parent["message_tree_id"], "language": parent["lang"],
                "chosen_message_id": chosen["message_id"], "rejected_message_id": rejected["message_id"],
                "chosen_rank": chosen["rank"], "rejected_rank": rejected["rank"],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    splits = {}
    identity = {}
    for split in ("train", "validation"):
        (path,) = args.source.glob(f"{split}-*.parquet")
        splits[split] = list(ranked_pairs(path))
        identity[split] = {"source": str(path.resolve()), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    heldout_groups = {row["group_id"] for row in splits["validation"]}
    seen = set()
    args.output.mkdir(parents=True, exist_ok=False)
    for split, limit in (("validation", 16), ("train", 64)):
        rows = []
        for row in sorted(splits[split], key=lambda row: row["language"] != "zh"):
            prompt = " ".join(row["prompt"].casefold().split())
            if prompt in seen or split == "train" and row["group_id"] in heldout_groups:
                continue
            seen.add(prompt)
            rows.append(row)
            if len(rows) == limit:
                break
        if len(rows) != limit:
            raise ValueError(f"Insufficient isolated human-ranked {split} pairs")
        output = args.output / f"{split}.jsonl"
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        output.write_bytes(content)
        identity[split].update(rows=len(rows), sha256=hashlib.sha256(content).hexdigest())
    (args.output / "manifest.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
