"""Measure the 'exclude 借了' heuristic, without a model, on all four splits."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from data.zh_skills.publish import FORMAT, SPLITS, VERSION, generate
from nanochat.reasoning.zh_format import object_answer, valid_format
from nanochat.training_routes.admission import parse_training_row, read_jsonl_snapshot


def _published(root, manifest):
    if manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
        raise ValueError("Unsupported curriculum format")
    for split in SPLITS:
        path = root / f"{split}.jsonl"
        raw = path.read_bytes()
        if path.is_symlink() or sha256(raw).hexdigest() != manifest["files"][path.name]:
            raise ValueError(f"Changed dataset {path}")
        count = 0
        for row in read_jsonl_snapshot(raw, path):
            if row["split"] != split:
                raise ValueError("Mixed splits")
            count += 1
            yield row
        if count != manifest["counts"][path.name]:
            raise ValueError(f"Invalid row count in {path}")
        if path.read_bytes() != raw:
            raise ValueError(f"Dataset changed during analysis: {path}")


def measure(rows):
    counts = {split: Counter() for split in SPLITS}
    seen = set()
    for row in rows:
        if row["task"] != "reasoning":
            continue
        if row["id"] in seen or row["split"] not in counts:
            raise ValueError("Duplicate case or invalid split")
        seen.add(row["id"])
        prompt, response = (m["content"] for m in row["messages"])
        ref = object_answer(response)
        if row["scoring"] != "reasoning" or not valid_format("reasoning", ref):
            raise ValueError("Evidence probe requires structured reasoning targets")
        lines = [s for s in prompt.splitlines() if s.startswith("[")]
        pairs = re.findall(r"^\[([A-Z])\] (.+)$", prompt, re.MULTILINE)
        facts = dict(pairs)
        labels = ref["evidence"]
        if (not facts or len(facts) != len(lines) or labels != row.get("evidence")
                or sorted(set(labels)) != labels or not set(labels) <= facts.keys()):
            raise ValueError("Invalid evidence labels")
        bucket = counts[row["split"]]
        bucket["cases"] += 1
        bucket["with_distractors"] += len(facts) > len(labels)
        bucket["keyword_support"] += any("借了" in facts[k] for k in labels)
        bucket["keyword_decoy"] += any("借了" in facts[k] for k in facts.keys() - set(labels))
        # Edit only irrelevant records. Ground truth and required premises stay fixed.
        for key, edit in (("original", False), ("paraphrased", True)):
            chosen = []
            for label, fact in facts.items():
                if edit and label not in labels:
                    fact = fact.replace("借了", "借走了")
                if "借了" not in fact:
                    chosen.append(label)
            bucket[key] += sorted(chosen) == labels
    if any(not c["cases"] for c in counts.values()):
        raise ValueError("Expected reasoning examples in every split")
    return {s: dict(c, original_rate=c["original"] / c["cases"],
                    paraphrased_rate=c["paraphrased"] / c["cases"]) for s, c in counts.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument("--data", type=Path)
    args = parser.parse_args(argv)
    path = args.data / "manifest.json" if args.data else args.config or Path("configs/training/zh_formal.json")
    raw = path.read_bytes()
    spec = parse_training_row(raw)
    rows = (_published(args.data, spec) if args.data else
            (row for group, _ in generate(spec["data"]) for row in group))
    result = measure(rows)
    if path.is_symlink() or path.read_bytes() != raw:
        raise ValueError("Input changed during analysis")
    print(json.dumps(dict(source_sha256=sha256(raw).hexdigest(), splits=result), indent=2))


if __name__ == "__main__":
    main()
